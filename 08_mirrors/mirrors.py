"""
08 · Mirrors: how an 18-segment space telescope brings a picture into focus.

Every mirror segment forms its own copy of the image. Misaligned (tip/tilt), the 18 copies land
in different places and out of focus; the segments are steered one by one until the copies stack,
then "phased" until the blur goes away. Loosely follows how JWST was aligned in 2022.

    python mirrors.py --preview   # contact sheet + half-res video (with sound)
    python mirrors.py             # full render
"""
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
from moon_mosaic import SR, note, ting, synth_pad, write_wav  # noqa: E402  same synth voices

PHOTO = ROOT / "assets" / "cat_head_nebula.jpg"
PREVIEW = "--preview" in sys.argv
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

W, H, FPS = 1080, 1920, 30
SPREAD = 120.0                  # px per hex unit: how far apart the 18 copies start
SIG0 = 3.0                      # blur of every copy before phasing (low, so each star shows 18x)
PMEAN = 4.0                     # copies combine as a power mean: bright stars survive in every copy,
                                # and once stacked the result is exactly the photo
RESID = 7.0                    # px, small offsets left after stacking, removed by phasing
T_HOOK = 0.7                    # s before the first segment moves
MOVE = 0.6                      # s per segment move
GAPS = (0.38, 0.12)             # spacing between moves: first -> last (accelerates)
T_PHASE = 2.2                   # s of focusing after the last move
T_HOLD = 2.6
T_SCATTER = 1.5                 # copies fly back out -> loops to the first frame
HUD_C, HUD_S = (540, 420), 25   # honeycomb diagram centre and hex size


# ----------------------------------------------------------------------------- geometry
def segments():
    """Axial coords of the 18 segments: rings 1 and 2 of a hex grid (centre is the hole)."""
    out = []
    for q in range(-2, 3):
        for r in range(-2, 3):
            s = -q - r
            d = max(abs(q), abs(r), abs(s))
            if 1 <= d <= 2:
                out.append((q, r, d))
    return out


def hex_xy(q, r):
    """Flat-top hex grid, unit size."""
    return 1.5 * q, np.sqrt(3) * (r + q / 2)


def hex_poly(cx, cy, s):
    a = np.radians(np.arange(6) * 60)
    return np.stack([cx + s * np.cos(a), cy + s * np.sin(a)], 1)


# ----------------------------------------------------------------------------- helpers
def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease_io(x):
    x = np.clip(x, 0, 1)
    return np.where(x < 0.5, 4 * x ** 3, 1 - (-2 * x + 2) ** 3 / 2)


def load_photo():
    im = np.asarray(Image.open(PHOTO).convert("RGB")).astype(np.float32) / 255
    s = H / im.shape[0]
    return cv2.resize(im, (int(round(im.shape[1] * s)), H), interpolation=cv2.INTER_AREA)


def text_layer(lines, y0, height=430):
    im = Image.new("RGBA", (W, height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    y = y0
    for txt, size, rgb in lines:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size)
        bb = dr.textbbox((0, 0), txt, font=font)
        x = (W - (bb[2] - bb[0])) / 2 - bb[0]
        for dx, dy in ((0, 3), (2, 2), (-2, 2)):              # soft shadow for the busy sky
            dr.text((x + dx, y - bb[1] + dy), txt, font=font, fill=(0, 0, 0, 170))
        dr.text((x, y - bb[1]), txt, font=font, fill=tuple(int(c * 255) for c in rgb) + (255,))
        y += (bb[3] - bb[1]) + 22
    a = np.asarray(im).astype(np.float32) / 255
    return a[..., :3], a[..., 3]


def composite(frame, layer, alpha, y=0):
    if alpha <= 0:
        return
    rgb, a = layer
    reg = frame[y:y + rgb.shape[0]]
    aa = a[..., None] * alpha
    reg[:] = reg * (1 - aa) + rgb * aa


# ----------------------------------------------------------------------------- audio
def synth_fx(arrivals, moves, t_focus0, t_focus1, t_scatter, n_samples):
    rng = np.random.default_rng(6)
    out = np.zeros((n_samples, 2))

    def add(sig, t0, g, pan):
        i0 = int(t0 * SR)
        if i0 >= n_samples:
            return
        sig = sig[: n_samples - i0]
        out[i0:i0 + len(sig), 0] += sig * g * np.cos(pan * np.pi / 2)
        out[i0:i0 + len(sig), 1] += sig * g * np.sin(pan * np.pi / 2)

    penta = [62, 64, 66, 69, 71, 74, 76, 78, 81]
    for k, (t, x, ring) in enumerate(arrivals):
        # mechanical click + a ting that climbs as more segments lock in
        L = int(0.05 * SR)
        tt = np.arange(L) / SR
        click = rng.standard_normal(L) * np.exp(-tt * 260) * 0.6 + np.sin(2 * np.pi * 1900 * tt) * np.exp(-tt * 120)
        add(click, t, 0.10, 0.5 + 0.35 * x)
        m = penta[min(k // 2, len(penta) - 1)] + (12 if ring == 1 else 0)
        add(ting(note(m), 1.1, rng), t + 0.005, 0.07, 0.5 + 0.35 * x)
    for t0, t1, x in moves:
        # servo whir during each move: rising tone + filtered noise
        L = int((t1 - t0) * SR)
        tt = np.arange(L) / SR
        f = 220 + 160 * tt / (t1 - t0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        env = np.sin(np.pi * np.clip(tt / (t1 - t0), 0, 1)) ** 2
        n = np.convolve(rng.standard_normal(L), np.ones(24) / 24, mode="same")
        add((np.sin(ph) * 0.6 + np.sin(2 * ph) * 0.2 + n * 0.8) * env, t0, 0.035, 0.5 + 0.35 * x)
    # focus: a rising shimmer
    L = int((t_focus1 - t_focus0 + 0.3) * SR)
    tt = np.arange(L) / SR
    env = smoothstep(tt / (t_focus1 - t_focus0)) * np.clip((L / SR - tt) / 0.3, 0, 1)
    sh = sum(np.sin(2 * np.pi * note(m) * tt * (1 + 0.003 * np.sin(2 * np.pi * 5 * tt))) for m in (86, 90, 93))
    add(sh * env, t_focus0, 0.025, 0.5)
    # scatter: whoosh (noise swept through a moving one-pole lowpass)
    L = int(T_SCATTER * SR)
    tt = np.arange(L) / SR
    nz = rng.standard_normal(L)
    a = 0.02 + 0.25 * np.sin(np.pi * tt / T_SCATTER) ** 2
    y = np.zeros(L)
    acc = 0.0
    for i in range(L):
        acc += a[i] * (nz[i] - acc)
        y[i] = acc
    add(y * np.sin(np.pi * tt / T_SCATTER), t_scatter, 0.5, 0.5)
    return out


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    rng = np.random.default_rng(11)
    src = load_photo()
    x_off = (src.shape[1] - W) / 2
    segs = segments()
    n = len(segs)

    # start offsets: the honeycomb pattern itself, rotated a little, plus jitter
    rot = np.radians(17)
    start = []
    for q, r, d in segs:
        x, y = hex_xy(q, r)
        x, y = x * np.cos(rot) - y * np.sin(rot), x * np.sin(rot) + y * np.cos(rot)
        start.append((x * SPREAD + rng.normal(0, 25), y * SPREAD * 1.15 + rng.normal(0, 25)))
    start = np.array(start)
    ang0 = rng.uniform(-5, 5, n)                    # degrees of clocking error
    resid = rng.normal(0, RESID, (n, 2))
    wob_ph = rng.uniform(0, 6.28, (n, 2))

    # schedule: random order, gaps shrinking from GAPS[0] to GAPS[1]
    order = rng.permutation(n)
    gaps = np.geomspace(GAPS[0], GAPS[1], n - 1)
    t_move = np.empty(n)
    t_move[order] = T_HOOK + np.concatenate([[0], np.cumsum(gaps)])
    t_stacked = t_move.max() + MOVE
    t_focus0, t_focus1 = t_stacked + 0.1, t_stacked + 0.1 + T_PHASE
    t_scatter = t_focus1 + T_HOLD
    t_end = t_scatter + T_SCATTER
    n_frames = int(round(t_end * FPS))
    print(f"stacked at {t_stacked:.1f}s, sharp at {t_focus1:.1f}s, {t_end:.1f}s total")

    blur0p = cv2.GaussianBlur(src, (0, 0), SIG0) ** PMEAN
    srcp = src ** PMEAN
    hook = text_layer([("a space telescope with 18 mirrors", 54, (1, 1, 1)),
                       ("starts out seeing 18 blurry copies", 38, (0.85, 0.85, 0.85))], 140)
    align = text_layer([("align them one by one…", 54, (1, 1, 1))], 140)
    focus = text_layer([("…then bring them into focus", 54, (1, 1, 1))], 140)
    done = text_layer([("18 mirrors, one picture", 60, (1, 1, 1)),
                       ("photo: NASA / ESA Hubble", 30, (0.7, 0.7, 0.7))], 140)

    def state(t):
        """Per-copy progress e (0 = scattered, 1 = stacked) and focus f (0 blurry, 1 sharp)."""
        e = ease_io((t - t_move) / MOVE)
        f = float(smoothstep((t - t_focus0) / T_PHASE))
        if t > t_scatter:                                         # fly back out, staggered
            u = (t - t_scatter) / T_SCATTER
            back = ease_io((u - order.argsort() / n * 0.35) / 0.65)
            e = e * (1 - back)
            f = f * (1 - float(smoothstep(u / 0.5)))
        return e, f

    def frame_at(t):
        e, f = state(t)
        img = blur0p
        if f > 0:
            s = SIG0 * (1 - f) ** 1.5
            img = srcp if s < 0.3 else cv2.GaussianBlur(src, (0, 0), s) ** PMEAN
        acc = np.zeros((H, W, 3), np.float32)
        for k in range(n):
            wob = 5 * (1 - e[k]) * np.sin(2.1 * t + wob_ph[k])
            dx, dy = start[k] * (1 - e[k]) + resid[k] * e[k] * (1 - f) + wob
            a = np.radians(ang0[k] * (1 - e[k]))
            c, s_ = np.cos(a), np.sin(a)
            # rotate about the frame centre, then translate (src x shifted by the crop)
            cx, cy = W / 2 + x_off, H / 2
            M = np.array([[c, -s_, W / 2 - c * cx + s_ * cy + dx],
                          [s_, c, H / 2 - s_ * cx - c * cy + dy]], np.float32)
            acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out = (acc / n) ** (1 / PMEAN)
        # honeycomb diagram
        hud = np.zeros((H, W, 3), np.float32)
        ha = np.zeros((H, W), np.float32)
        cv2.circle(ha, HUD_C, int(HUD_S * 4.6), 0.55, -1, cv2.LINE_AA)
        for k, (q, r, d) in enumerate(segs):
            x, y = hex_xy(q, r)
            poly = hex_poly(HUD_C[0] + x * HUD_S, HUD_C[1] + y * HUD_S, HUD_S * 0.9)
            moving = 0 < (t - t_move[k]) < MOVE and t < t_scatter
            lit = e[k]
            gold = np.array([0.95, 0.74, 0.30])
            colr = gold * (0.22 + 0.78 * lit)
            if moving:
                colr = colr + 0.25 * (0.5 + 0.5 * np.sin((t - t_move[k]) * 30))
            colr = colr + f * 0.08
            pts = np.round(poly * 16).astype(np.int32)
            cv2.fillPoly(hud, [pts], tuple(float(v) for v in np.clip(colr, 0, 1)), cv2.LINE_AA, shift=4)
            cv2.fillPoly(ha, [pts], 1.0, cv2.LINE_AA, shift=4)
        hud_alpha = 1 - smoothstep((t - t_focus1 - 0.4) / 0.6) + smoothstep((t - t_scatter - 0.6) / 0.6)
        ha = ha[..., None] * min(hud_alpha, 1.0)
        out = out * (1 - ha) + hud * ha
        a_hook = 1 - smoothstep((t - T_HOOK - 0.8) / 0.3)
        a_align = smoothstep((t - T_HOOK - 0.9) / 0.3) * (1 - smoothstep((t - t_stacked + 0.1) / 0.3))
        a_focus = smoothstep((t - t_stacked) / 0.3) * (1 - smoothstep((t - t_focus1 + 0.2) / 0.3))
        a_done = smoothstep((t - t_focus1) / 0.4) * (1 - smoothstep((t - t_scatter - 0.2) / 0.3))
        a_hook = max(a_hook, smoothstep((t - t_end + 0.5) / 0.4))      # back for the loop
        for lay, al in ((hook, a_hook), (align, a_align), (focus, a_focus), (done, a_done)):
            composite(out, lay, al)
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # audio
    arrivals, moves = [], []
    for k in order:
        x = np.clip(start[k][0] / (SPREAD * 3.5), -1, 1)
        arrivals.append((t_move[k] + MOVE, x, segs[k][2]))
        moves.append((t_move[k], t_move[k] + MOVE, x))
    ns = int(t_end * SR)
    mix = synth_fx(arrivals, moves, t_focus0, t_focus1, t_scatter, ns) + synth_pad(ns, t_focus1, t_end)
    wav = HERE / ("preview.wav" if PREVIEW else "mirrors_audio.wav")
    write_wav(wav, mix)

    silent = HERE / ("preview_silent.mp4" if PREVIEW else "mirrors_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    key_t = [0.5, T_HOOK + 1.5, T_HOOK + 3.5, t_stacked - 0.2, t_focus0 + 1.0, t_focus1 + 1.0,
             t_scatter + 0.6, t_end - 0.05]
    keys = {int(k * FPS) for k in key_t}
    thumbs = []
    for i in range(n_frames):
        fr = frame_at(i / FPS)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
            if PREVIEW and i == int((t_focus1 + 1.0) * FPS):
                cv2.imwrite(str(HERE / "preview_sharp.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            if PREVIEW and i == int(0.5 * FPS):
                cv2.imwrite(str(HERE / "preview_start.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    proc.stdin.close()
    proc.wait()
    if PREVIEW:
        sheet = np.concatenate([cv2.resize(t, (270, 480), interpolation=cv2.INTER_AREA) for t in thumbs], 1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    final = HERE / ("preview.mp4" if PREVIEW else "mirrors_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({t_end:.1f}s) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
