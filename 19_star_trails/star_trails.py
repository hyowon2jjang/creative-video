"""
19 · What if you left your camera open all night?

Star trails from 3,187 real stars (ESA Hipparcos, brighter than magnitude 5.6), on the night of
23-24 December 2026. Three places, three skies:
  New Delhi, looking north   - tilted circles around Polaris, half of them cut by the ground
  the equator, looking east  - the stars rise straight up
  the North Pole, looking up - perfect circles (polar night: dark all 24 hours)
Stereographic lens (circles stay circles). Star colours from B-V.

    python star_trails.py --stills    # a few frames only
    python star_trails.py --preview   # contact sheet + half-res video (with sound)
    python star_trails.py             # full render
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from skyfield.api import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "09_venus_flower"))
sys.path.insert(0, str(ROOT / "07_moon_mosaic"))
import venus as V  # noqa: E402  text, synth
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SM = V.smoothstep

# ----------------------------------------------------------------------------- stars
rows = [ln.split("\t") for ln in (HERE / "hip_bright.tsv").read_text().splitlines()
        if ln and ln[0] not in "#-" and ln.strip()[:1].isdigit()]
rows = [r for r in rows if len(r) > 4 and all(c.strip() for c in r[1:5])]
RA = np.radians([float(r[1]) for r in rows])
DEC = np.radians([float(r[2]) for r in rows])
MAG = np.array([float(r[3]) for r in rows])
BV = np.array([float(r[4]) for r in rows])
print(f"{len(MAG)} stars")


def bv_rgb(bv):
    """Rough star colour from B-V, then pushed a bit more vivid, as long exposures look."""
    k = np.array([-0.3, 0.0, 0.4, 0.65, 1.0, 1.4, 1.8])
    c = np.array([[0.55, 0.68, 1.0], [0.75, 0.84, 1.0], [0.95, 0.96, 1.0], [1.0, 0.94, 0.80],
                  [1.0, 0.80, 0.56], [1.0, 0.66, 0.38], [1.0, 0.55, 0.30]])
    out = np.stack([np.interp(bv, k, c[:, j]) for j in range(3)], -1)
    g = out.mean(1, keepdims=True)
    out = g + (out - g) * 1.5
    return np.clip(out / out.max(1, keepdims=True), 0, 1)


COL = bv_rgb(BV).astype(np.float32)
BRI = np.clip(10 ** (-0.4 * (MAG - 2.2)), 0.0, 2.5) ** 0.55          # faint stars still show
THICK = np.where(MAG < 1.0, 3, np.where(MAG < 2.6, 2, 1))

# sidereal time: 7 pm IST on 23 Dec 2026 = 13:30 UT
ts = load.timescale()
GMST0 = ts.utc(2026, 12, 23, 13.5).gmst                               # hours


def enu(lat, lst_h):
    """Unit vectors (east, north, up) of every star for one or more sidereal times (hours)."""
    phi = np.radians(lat)
    h = np.radians(np.atleast_1d(lst_h)[:, None] * 15.0) - RA[None, :]
    cd, sd = np.cos(DEC), np.sin(DEC)
    e = -cd * np.sin(h)
    n = sd * np.cos(phi) - cd * np.cos(h) * np.sin(phi)
    u = sd * np.sin(phi) + cd * np.cos(h) * np.cos(phi)
    return np.stack([e, n, u], -1)                                    # (times, stars, 3)


class Camera:
    def __init__(self, az, alt, half_fov=None, f=None, cy=H / 2, north_up=False):
        a, b = np.radians(az), np.radians(alt)
        self.fw = np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])
        if north_up:                                                   # looking at the zenith
            up = np.array([0.0, 1.0, 0.0])
        else:
            up = np.array([0.0, 0.0, 1.0])
        self.rt = np.cross(self.fw, up)
        self.rt /= np.linalg.norm(self.rt)
        self.up = np.cross(self.rt, self.fw)
        self.f = f if f is not None else (H / 2) / (2 * np.tan(np.radians(half_fov) / 2))
        self.cy = cy

    def project(self, v):
        c = v @ self.fw
        k = 2 * self.f / np.maximum(1 + c, 1e-3)
        return np.stack([W / 2 + (v @ self.rt) * k, self.cy - (v @ self.up) * k], -1)


# ----------------------------------------------------------------------------- the three skies
# (name, latitude, camera, local hours after 7 pm: start, pre-drawn at scene start, end)
SCENES = [
    dict(key="delhi", lat=28.61, lon=77.21, cam=Camera(0, 37, half_fov=52), t0=0.0, t1=4.7,
         h_pre=2.0, h_end=11.0),
    dict(key="equator", lat=0.0, lon=77.21, cam=Camera(90, 36, half_fov=52), t0=4.7, t1=8.2,
         h_pre=0.35, h_end=6.0),
    dict(key="pole", lat=90.0, lon=77.21, cam=Camera(0, 90, f=530, north_up=True), t0=8.2, t1=13.6,
         h_pre=0.5, h_end=24.0, t_draw=11.6),
]
T_END = 13.6
XF = 0.35                                                              # crossfade between skies


def hours_at(sc, t):
    """Hours of exposure so far in this scene (0 = 7 pm)."""
    t_draw = sc.get("t_draw", sc["t1"])
    x = np.clip((t - sc["t0"]) / (t_draw - sc["t0"]), 0, 1)
    x = 0.82 * x + 0.18 * (1 - (1 - x) ** 2)                           # a touch of ease-out
    return sc["h_pre"] + (sc["h_end"] - sc["h_pre"]) * x


def lst(sc, hours):
    return GMST0 + sc["lon"] / 15.0 + hours * 1.00274


def scene_at(t):
    for sc in SCENES:
        if t < sc["t1"]:
            return sc
    return SCENES[-1]


# ----------------------------------------------------------------------------- rendering
def glow(m, sig):
    small = cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sig / 4), (W, H), interpolation=cv2.INTER_LINEAR)


def backgrounds():
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    rng = np.random.default_rng(19)
    xs = np.arange(W, dtype=np.float32)
    out = {}
    for sc in SCENES:
        cam = sc["cam"]
        if sc["key"] == "pole":
            r = np.hypot(xx - W / 2, yy - cam.cy)
            r_hor = 2 * cam.f                                          # 90 deg from the zenith
            v = np.clip(r / r_hor, 0, 1)[..., None]
            sky = np.float32([0.010, 0.020, 0.055]) * (1 - v) + np.float32([0.05, 0.075, 0.13]) * v
            snow = SM((r - r_hor + 4) / 8)[..., None]
            ground = snow.astype(np.float32)
            gcol = np.float32([0.05, 0.065, 0.09])
        else:
            hz = cam.project(np.array([[0.0, 1.0, 0.0]]) if sc["key"] == "delhi" else np.array([[1.0, 0.0, 0.0]]))
            hy = float(hz[0, 1])
            v = np.clip((hy - yy) / hy, 0, 1)[..., None]
            if sc["key"] == "delhi":     # city glow low in the north
                hzc = np.float32([0.16, 0.12, 0.11])
            else:
                hzc = np.float32([0.05, 0.10, 0.14])
            sky = np.float32([0.012, 0.022, 0.06]) * v ** 0.6 + hzc * (1 - v) ** 3 + np.float32([0.03, 0.04, 0.08]) * (1 - v)
            ridge = hy + 10 * np.sin(xs / 160 + 1.0) + 5 * np.sin(xs / 47 + 2.0) + 6
            ground = (yy >= ridge[None, :]).astype(np.float32)
            if sc["key"] == "delhi":
                for tx in (70, 205, 990):                              # round trees
                    h = rng.uniform(70, 120)
                    crown = ((xx - tx) / (h * 0.42)) ** 2 + ((yy - (hy - h * 0.75)) / (h * 0.5)) ** 2 < 1
                    trunk = (np.abs(xx - tx) < 4) & (yy > hy - h * 0.4)
                    ground = np.maximum(ground, (crown | trunk).astype(np.float32))
                # the camera on its tripod
                g = np.zeros((H, W), np.float32)
                cx, cy = 560, hy + 4
                for dx in (-70, 0, 66):
                    cv2.line(g, (cx, int(cy - 120)), (cx + dx, int(cy + 20)), 1.0, 6, cv2.LINE_AA)
                cv2.rectangle(g, (cx - 38, int(cy - 160)), (cx + 38, int(cy - 112)), 1.0, -1, cv2.LINE_AA)
                cv2.circle(g, (cx + 38, int(cy - 136)), 18, 1.0, -1, cv2.LINE_AA)
                cv2.rectangle(g, (cx - 22, int(cy - 172)), (cx + 6, int(cy - 158)), 1.0, -1, cv2.LINE_AA)
                ground = np.maximum(ground, g)
            else:
                for tx, lean, h in ((110, 0.22, 330), (250, -0.12, 230), (930, -0.25, 380)):   # palms
                    g = np.zeros((H, W), np.float32)
                    pts = []
                    for s in np.linspace(0, 1, 30):
                        pts.append((tx + lean * h * s ** 1.6, hy + 10 - h * s))
                    pts = np.int32(np.array(pts) * 16)
                    cv2.polylines(g, [pts], False, 1.0, 11, cv2.LINE_AA, shift=4)
                    top = pts[-1] / 16
                    for ang in (12, 35, 62, 90, 118, 145, 168, 200, 340):     # fronds arch up, then droop
                        a = np.radians(ang + lean * 40)
                        L = h * (0.34 if 20 < ang < 160 else 0.26)
                        s_ = np.linspace(0, 1, 24)
                        fx = top[0] + np.cos(a) * L * s_
                        fy = top[1] - np.sin(a) * L * s_ + 0.75 * L * s_ ** 2
                        for k in range(3):                             # tapering thickness
                            seg = slice(k * 8, k * 8 + 9)
                            pts_f = np.int32(np.stack([fx[seg], fy[seg]], -1) * 16)
                            cv2.polylines(g, [pts_f], False, 1.0, (9, 6, 3)[k], cv2.LINE_AA, shift=4)
                    ground = np.maximum(ground, g)
            ground = cv2.GaussianBlur(ground, (0, 0), 0.8)[..., None]
            gcol = np.float32([0.008, 0.010, 0.016])
        out[sc["key"]] = (sky.astype(np.float32), ground.astype(np.float32), gcol)
    return out


class Exposure:
    """One long exposure: trails are added up as the sky turns."""

    def __init__(self, sc):
        self.sc = sc
        self.acc = np.zeros((H, W, 3), np.float32)
        self.h_done = 0.0
        self.pos = None
        self.add(sc["h_pre"])

    def add(self, h_to):
        sc, cam = self.sc, self.sc["cam"]
        if h_to <= self.h_done + 1e-6:
            return
        n = max(2, int(np.ceil((h_to - self.h_done) * 15 / 1.2)) + 1)      # <= 1.2 deg per step
        hs = np.linspace(self.h_done, h_to, n)
        v = enu(sc["lat"], lst(sc, hs))                                    # (n, stars, 3)
        p = cam.project(v)
        alt = v[..., 2]
        ext = SM(alt / 0.12) * (0.55 + 0.45 * SM(alt / 0.5))               # low stars dim out
        fwd = v @ cam.fw > -0.2
        keep = (fwd & (alt > -0.02)).any(0) & ((p[..., 0] > -60) & (p[..., 0] < W + 60) &
                                              (p[..., 1] > -60) & (p[..., 1] < H + 60)).any(0)
        tmp = np.zeros_like(self.acc)                                      # max-blend: crossings stay bright
        for j in np.nonzero(keep)[0]:
            b = BRI[j] * 0.68
            seg_ok = (alt[:-1, j] > -0.02) & (alt[1:, j] > -0.02) & fwd[:-1, j]
            if not seg_ok.any():
                continue
            pts = np.int32(np.round(p[:, j] * 16))
            col = tuple(float(c) for c in COL[j] * b * float(ext[:, j].mean()))
            if seg_ok.all():
                cv2.polylines(tmp, [pts], False, col, int(THICK[j]), cv2.LINE_AA, shift=4)
            else:
                for i in np.nonzero(seg_ok)[0]:
                    cv2.line(tmp, tuple(pts[i]), tuple(pts[i + 1]), col, int(THICK[j]), cv2.LINE_AA, shift=4)
        np.maximum(self.acc, tmp, out=self.acc)
        self.h_done = h_to
        self.pos, self.alt = p[-1], alt[-1]

    def image(self):
        a = self.acc
        heads = np.zeros((H, W), np.float32)
        bright = np.nonzero((MAG < 2.3) & (self.alt > 0.02))[0]
        for j in bright:
            x, y = self.pos[j]
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(heads, (int(x * 4), int(y * 4)), int(4 * (2 + 2.2 * (2.3 - MAG[j]) / 3.8)),
                           float(min(BRI[j], 1.6)), -1, cv2.LINE_AA, shift=2)
        img = a * 1.0 + glow(a, 6) * 0.9
        img += (heads * 0.7 + glow(heads, 10) * 1.2)[..., None] * np.float32([1.0, 0.97, 0.92])
        return img


def clock_text(hours):
    m = int(round((19 + hours) * 60)) % (24 * 60)
    hh, mm = divmod(m, 60)
    ap = "am" if hh < 12 else "pm"
    return f"{(hh % 12) or 12}:{mm:02d} {ap}"


def main():
    t0w = time.time()
    bgs = backgrounds()
    TL = V.text_layer
    grey = (0.85, 0.85, 0.85)
    GOLD = (1.0, 0.86, 0.55)
    hook = TL([("What if you left your camera", 56, (1, 1, 1)), ("open all night?", 56, (1, 1, 1))])
    t_delhi = TL([("New Delhi, looking north", 50, (1, 1, 1)), ("every star circles Polaris", 40, grey)])
    t_eq = TL([("on the equator, looking east", 50, (1, 1, 1)), ("the stars rise straight up", 40, grey)])
    t_pole = TL([("at the North Pole, looking up", 50, (1, 1, 1)), ("dark all day in December", 40, grey)])
    t_end = TL([("where you stand", 58, GOLD), ("decides the shape of the sky", 58, GOLD)])
    credit = TL([("3,187 real stars: ESA Hipparcos catalogue  ·  night of Dec 23, 2026", 25, (0.62, 0.62, 0.62))], 60)
    clocks = {}

    def clock_layer(s):
        if s not in clocks:
            clocks[s] = TL([(s, 44, (0.92, 0.92, 0.92))], 70)
        return clocks[s]

    def band(t, a, b, d=0.25):
        return float(SM((t - a) / d)) * (1 - float(SM((t - b + d) / d)))

    exps = {}

    def sky_image(sc, t):
        if sc["key"] not in exps:
            exps[sc["key"]] = Exposure(sc)
        e = exps[sc["key"]]
        e.add(hours_at(sc, t))
        sky, ground, gcol = bgs[sc["key"]]
        out = sky + e.image()
        return out * (1 - ground) + gcol * ground

    frame0 = None

    def frame_at(i):
        nonlocal frame0
        t = i / FPS
        sc = scene_at(t)
        out = sky_image(sc, t)
        k = SCENES.index(sc)
        if k + 1 < len(SCENES) and t > sc["t1"] - XF:                      # cross into the next sky
            nx = SCENES[k + 1]
            x = float(SM((t - sc["t1"] + XF) / XF))
            out = out * (1 - x) + sky_image(nx, nx["t0"]) * x
        if t > T_END - 0.45:
            if frame0 is None:
                frame0 = frame0_img
            x = float(SM((t - T_END + 0.45) / 0.42))
            out = out * (1 - x) + frame0 * x
        a_hook = max(1 - float(SM((t - 2.0) / 0.3)), float(SM((t - T_END + 0.45) / 0.35)))
        V.composite(out, hook, a_hook, 150)
        V.composite(out, t_delhi, band(t, 2.05, SCENES[0]["t1"] - 0.05), 150)
        V.composite(out, t_eq, band(t, SCENES[1]["t0"] + 0.15, SCENES[1]["t1"] - 0.05), 150)
        V.composite(out, t_pole, band(t, SCENES[2]["t0"] + 0.15, 11.5), 150)
        V.composite(out, t_end, band(t, 11.6, T_END - 0.35), 150)
        V.composite(out, credit, band(t, 2.05, T_END - 0.35), 1855)
        a_clk = band(t, 0.6, 11.9) * (1 - band(t, sc["t1"] - XF, sc["t1"] + 0.1, 0.15) * 0.0)
        if a_clk > 0.01:
            V.composite(out, clock_layer(clock_text(hours_at(sc, t))), a_clk * 0.9, 1760)
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # frame 0 for the loop: Delhi as it opens (rendered on a separate exposure)
    _e = Exposure(SCENES[0])
    _sky, _g, _gc = bgs["delhi"]
    frame0_img = (_sky + _e.image()) * (1 - _g) + _gc * _g

    key_t = [0.0, 1.5, 3.0, 4.5, 5.2, 6.5, 7.9, 8.6, 9.8, 11.0, 12.3, T_END - 0.04]
    keys = {int(round(k * FPS)) for k in key_t}

    def sheet(frames, name):
        ims = [cv2.resize(f, (240, 427), interpolation=cv2.INTER_AREA) for f in frames]
        cv2.imwrite(str(HERE / name), cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))

    nfr = int(round(T_END * FPS))
    if "--stills" in sys.argv:
        thumbs, big = [], {}
        for i in range(nfr):
            if i % 2 and i not in keys:                                    # exposures need every step
                t = i / FPS
                sc = scene_at(t)
                sky_image(sc, t)
                continue
            fr = frame_at(i)
            if i in keys:
                thumbs.append(fr)
            if i in (int(4.4 * FPS), int(7.9 * FPS), int(12.3 * FPS)):
                big[i] = fr
        sheet(thumbs, "preview_stills.png")
        for nm, (i, fr) in zip("abc", sorted(big.items())):
            cv2.imwrite(str(HERE / f"preview_{nm}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        print(f"stills in {time.time() - t0w:.0f}s")
        return

    # ------------------------------------------------------------------ audio
    ns = int(T_END * SR)
    events = []
    for sc in SCENES:
        t_draw = sc.get("t_draw", sc["t1"])
        g_t = np.linspace(sc["t0"], t_draw, 1500)
        v = enu(sc["lat"], lst(sc, hours_at(sc, g_t)))
        p = sc["cam"].project(v)
        sel = np.nonzero(MAG < (2.4 if sc["key"] != "pole" else 2.2))[0]
        for j in sel:
            if sc["key"] == "equator":         # a note as each bright star rises
                s = np.sign(v[:, j, 2])
            else:                              # a note as each bright star crosses the meridian
                s = np.sign(v[:, j, 0])
            idx = np.nonzero(np.diff(s) != 0)[0]
            for i0 in idx:
                if sc["key"] != "equator" and v[i0, j, 2] < 0.03:
                    continue
                x = float(np.clip((p[i0, j, 0] - W / 2) / (W / 2), -1, 1))
                u = float(np.clip((2.4 - MAG[j]) / 3.9, 0, 1))         # brighter -> lower
                L = 0.27 + 1.46 * u
                events.append((float(g_t[i0]), L, x, 6))
    events.sort()
    print(f"{len(events)} notes")
    bells = [(sc["t0"] + (0.02 if k == 0 else 0.0), 0.0) for k, sc in enumerate(SCENES)]
    mix = V.synth_lines(events, bells, (SCENES[0]["t1"] - 0.6, SCENES[0]["t1"] + 0.1), ns)
    # second whoosh into the pole
    w2 = V.synth_lines([], [], (SCENES[1]["t1"] - 0.6, SCENES[1]["t1"] + 0.1), ns)
    mix += w2
    # the shutter opens at frame 0
    rng_c = np.random.default_rng(7)
    for dt_, g in ((0.0, 0.5), (0.05, 0.35)):
        L = int(0.03 * SR)
        nz = rng_c.standard_normal(L) * np.exp(-np.arange(L) / (0.006 * SR))
        nz = np.convolve(nz, np.ones(3) / 3, "same")
        i0 = int((0.01 + dt_) * SR)
        mix[i0:i0 + L] += nz[:, None] * g
    rng = np.random.default_rng(4)
    for j, m_ in enumerate((50, 57, 62, 66)):                           # chord under the hook
        sig = V.mallet(note(m_ + 12), 2.4, rng)
        i0 = int((0.05 + 0.09 * j) * SR)
        mix[i0:i0 + len(sig)] += sig[:, None] * 0.08
    mix += synth_pad(ns, 11.6, T_END)
    wav = HERE / ("preview.wav" if PREVIEW else "star_trails_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "star_trails_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    thumbs = []
    for i in range(nfr):
        fr = frame_at(i)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    if PREVIEW:
        sheet(thumbs, "preview_sheet.png")
    final = HERE / ("preview.mp4" if PREVIEW else "star_trails_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({T_END:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
