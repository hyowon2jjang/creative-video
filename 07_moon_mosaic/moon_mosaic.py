"""
07 · Moon mosaic: the first step on the moon, rebuilt from photos of the moon.

Adaptive quadtree photomosaic. The picture starts as a 4x4 grid of big moon tiles;
the tile that differs most from the photo keeps getting split into four, and each
quarter gets its own best-matching moon (9 NASA moon-phase photos x 8 rotations/flips).
Tiles never overlap: every split divides an existing square exactly.

    python moon_mosaic.py --preview   # contact sheet + half-res video
    python moon_mosaic.py             # full render
"""
import heapq
import subprocess
import sys
import time
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MOON = ROOT / "assets" / "moon"
PREVIEW = "--preview" in sys.argv
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

W, H, FPS = 1080, 1920, 30
N = 1024                 # quadtree coordinates (square)
SC = 2                   # canvas = N*SC px, downsampled to W for output
CANVAS = N * SC
START = 256              # first grid: 4x4 tiles of 256
MIN = 8                  # smallest tile (in N coords) -> 128 x 128 at the finest
MAX_LEAVES = 9000
GAIN_LO, GAIN_HI = 0.4, 3.0
# "tint": grey moons coloured like the photo | "gain": original moon colours, brightness only,
# photo turned black & white | "raw": original moons untouched, only chosen
MODE = "raw"

IMG_Y = 470              # top of the square picture in the frame
T_INTRO, T_BUILD, T_HOLD = 0.9, 8.6, 1.0
T_ZOOM, T_END = 3.0, 0.7 # zoom into the finest tiles until 4x4 fill the square (= the first frame)
ZOOM_AT = (640, 300)     # N coords, near the helmet
ZOOM_WIN = 4 * MIN
POP = 0.2                # s, the four children pop up inside their own cells
ORDER = "error"          # "error": worst cell first | "wave": level by level, diagonal sweep
A_EXP = 6.0              # how strongly the split rate accelerates (error order)

TILE_FILES = ["new-moon.jpg", "waxing-crescent.jpg", "first-quarter.jpg", "waxing-gibbous.jpg",
              "full.webp", "fullmoon.jpg", "waning-gibbous.webp", "third-quarter.webp",
              "waning-crescent.webp"]


# ----------------------------------------------------------------------------- tiles
def load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255


def disc_square(img, ref):
    """Square crop around the moon disc (bbox found on a bright reference of the same layout)."""
    m = ref.max(axis=2) > 0.08
    ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    r = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * 1.02
    y0, x0 = int(round(cy - r)), int(round(cx - r))
    s = int(round(2 * r))
    pad = np.zeros((img.shape[0] + 2 * s, img.shape[1] + 2 * s, 3), np.float32)
    pad[s:s + img.shape[0], s:s + img.shape[1]] = img
    return pad[y0 + s:y0 + 2 * s, x0 + s:x0 + 2 * s]


def load_tiles():
    ref640 = load_rgb(MOON / "full.webp")
    base = []
    for f in TILE_FILES:
        im = load_rgb(MOON / f)
        ref = im if im.shape != ref640.shape else ref640
        sq = cv2.resize(disc_square(im, ref), (512, 512), interpolation=cv2.INTER_AREA)
        if MODE == "tint":               # grey: the colour comes from the photo, not the moon
            sq = np.repeat(lum(sq)[..., None], 3, axis=2)
        base.append(sq)
    tiles = base                         # original orientation only, no rotations or flips
    # pyramid at every canvas size a tile can have
    sizes = [START * SC >> i for i in range(int(np.log2(START // MIN)) + 1)]
    pyr = {s: np.stack([cv2.resize(t, (s, s), interpolation=cv2.INTER_AREA) for t in tiles]) for s in sizes}
    return tiles, pyr, len(base)


def lum(x):
    return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114


# ----------------------------------------------------------------------------- target
def load_target():
    im = load_rgb(MOON / "first_step.webp")
    h, w = im.shape[:2]
    s = min(h, w)
    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    if MODE != "tint":
        im = np.repeat(lum(im)[..., None], 3, axis=2)
    return cv2.resize(im, (CANVAS, CANVAS), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- quadtree
class Mosaic:
    def __init__(self, target, pyr):
        self.target = target
        self.pyr = pyr
        self.k = 8
        small = pyr[min(pyr)]
        self.sig = lum(np.stack([cv2.resize(t, (self.k, self.k), interpolation=cv2.INTER_AREA)
                                 for t in small])).reshape(len(small), -1)
        self.tmean = pyr[min(pyr)].reshape(len(self.sig), -1, 3).mean(axis=1)   # per tile rgb mean
        self.tlum = lum(self.tmean)

    def choose(self, x, y, s):
        """Best tile for the cell (x, y, size s in N coords) -> (index, rgb gain)."""
        cell = self.target[y * SC:(y + s) * SC, x * SC:(x + s) * SC]
        c8 = lum(cv2.resize(cell, (self.k, self.k), interpolation=cv2.INTER_AREA)).ravel()
        g = np.clip(c8.mean() / (self.tlum + 1e-3), GAIN_LO, GAIN_HI)
        if MODE == "raw":
            g = np.ones_like(g)
        err = ((self.sig * g[:, None] - c8[None]) ** 2).sum(axis=1)
        i = int(np.argmin(err))
        if MODE != "tint":
            return i, np.full(3, g[i], np.float32)
        cm = cell.reshape(-1, 3).mean(axis=0)
        # grey tile coloured so its mean matches the cell's mean colour
        return i, np.clip(cm / (self.tlum[i] + 1e-3), 0, GAIN_HI)

    def render(self, i, gain, s):
        return np.clip(self.pyr[s * SC][i] * gain, 0, 1)

    def error(self, x, y, s, img):
        cell = self.target[y * SC:(y + s) * SC, x * SC:(x + s) * SC]
        k = min(s * SC, 32)
        a = cv2.resize(cell, (k, k), interpolation=cv2.INTER_AREA)
        b = cv2.resize(img, (k, k), interpolation=cv2.INTER_AREA)
        return float(((a - b) ** 2).mean()) * s * s

    def build(self):
        """Greedy split order. Returns initial leaves and the list of splits."""
        nodes = []          # (x, y, s, tile, gain)
        heap = []

        def add(x, y, s):
            i, g = self.choose(x, y, s)
            nid = len(nodes)
            nodes.append((x, y, s, i, g))
            if s > MIN:
                e = self.error(x, y, s, self.render(i, g, s))
                heapq.heappush(heap, (-e, nid))
            return nid

        init = [add(x, y, START) for y in range(0, N, START) for x in range(0, N, START)]
        splits = []         # (parent id, [4 child ids])
        leaves = len(init)
        while heap and leaves < MAX_LEAVES:
            _, nid = heapq.heappop(heap)
            x, y, s, _, _ = nodes[nid]
            h = s // 2
            kids = [add(x, y, h), add(x + h, y, h), add(x, y + h, h), add(x + h, y + h, h)]
            splits.append((nid, kids))
            leaves += 3
        return nodes, init, splits


# ----------------------------------------------------------------------------- text
def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def text_layer(lines, y0, height=420):
    im = Image.new("RGBA", (W, height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    y = y0
    for txt, size, rgb in lines:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size)
        bb = dr.textbbox((0, 0), txt, font=font)
        dr.text(((W - (bb[2] - bb[0])) / 2 - bb[0], y - bb[1]), txt, font=font, fill=tuple(int(c * 255) for c in rgb) + (255,))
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


# ----------------------------------------------------------------------------- timelines
def wave_timeline(nodes, splits):
    """Alternative order: one level at a time, each level sweeping as a diagonal wave."""
    sizes = sorted({nodes[p][2] for p, _ in splits}, reverse=True)
    weights = np.array([1.0 + 0.4 * k for k in range(len(sizes))])
    gap = POP + 0.08
    durs = weights / weights.sum() * (T_BUILD - gap * (len(sizes) - 1))
    starts = T_INTRO + np.concatenate([[0], np.cumsum(durs + gap)[:-1]])
    rng = np.random.default_rng(3)
    t_of = []
    for p, _ in splits:
        x, y, s, _, _ = nodes[p]
        lv = sizes.index(s)
        key = ((x + y + s) / (2 * N - s)) * 0.94 + rng.uniform(0, 0.06)
        t_of.append(starts[lv] + durs[lv] * key)
    order = np.argsort(t_of, kind="stable")
    return np.array(t_of)[order], [splits[j] for j in order]


# ----------------------------------------------------------------------------- audio
SR = 48000
PENTA = [0, 2, 4, 7, 9]          # D major pentatonic, relative to D


def note(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def ting(f, dur, rng):
    """Soft glassy ting: sine + inharmonic partials, quick attack, exponential decay."""
    L = int(dur * SR)
    t = np.arange(L) / SR
    s = np.zeros(L)
    for ratio, amp, dec in ((1.0, 1.0, 1.0), (2.76, 0.28, 2.2), (5.4, 0.1, 4.0)):
        s += amp * np.sin(2 * np.pi * f * ratio * t + rng.uniform(0, 6.28)) * np.exp(-t * dec * 6 / dur)
    s *= np.clip(t / 0.003, 0, 1)
    return s


def synth_ticks(events, n_samples):
    """events: (time, x in 0..1, size, brightness 0..1). Bigger tile -> lower & louder."""
    rng = np.random.default_rng(4)
    out = np.zeros((n_samples, 2))
    cache = {}
    for t, x, s, b in events:
        lv = int(np.log2(START // s))                      # 0 for the 256 tiles
        deg = int(np.clip(b * 9.99, 0, 9))                 # brightness picks the note
        m = 50 + 12 * (lv // 2) + 12 * (deg // 5) + PENTA[deg % 5] + (7 if lv % 2 else 0)
        dur = 1.6 / (1 + 0.55 * lv)
        key = (m, round(dur, 2))
        if key not in cache:
            cache[key] = ting(note(m), dur, rng)
        clip = cache[key]
        g = 0.2 * (s / START) ** 0.42 * rng.uniform(0.8, 1.0)
        i0 = int((t + rng.uniform(0, 0.012)) * SR)
        if i0 >= n_samples:
            continue
        seg = clip[: n_samples - i0]
        pan = 0.15 + 0.7 * x
        out[i0:i0 + len(seg), 0] += seg * g * np.cos(pan * np.pi / 2)
        out[i0:i0 + len(seg), 1] += seg * g * np.sin(pan * np.pi / 2)
    return out


def synth_pad(n_samples, t_done, t_end):
    """Slow D major pad that swells with the build, a bell chord at completion, fade at the end."""
    t = np.arange(n_samples) / SR
    out = np.zeros((n_samples, 2))
    chords = [[50, 57, 62, 66], [47, 54, 59, 62], [43, 50, 55, 59], [45, 52, 57, 61]]
    bar = t_done / 4                                   # completion lands on a downbeat
    nb = int(np.ceil(t_end / bar)) + 1
    for b in range(nb):
        ch = chords[b % 4] if b < 4 else [50, 57, 62, 66, 69]
        a0, a1 = b * bar, (b + 1) * bar
        i0, i1 = int(max(a0 - 0.4, 0) * SR), min(int((a1 + 0.8) * SR), n_samples)
        if i0 >= n_samples:
            break
        tt = t[i0:i1]
        env = np.clip((tt - (a0 - 0.4)) / 0.8, 0, 1) * np.clip(((a1 + 0.8) - tt) / 0.8, 0, 1)
        swell = 0.4 + 0.6 * np.clip(tt / t_done, 0, 1)
        for m in ch:
            for det, side in ((-0.1, 0), (0.1, 1)):
                f = note(m) * 2 ** (det / 12)
                out[i0:i1, side] += 0.016 * env * swell * (np.sin(2 * np.pi * f * tt)
                                                           + 0.2 * np.sin(4 * np.pi * f * tt))
    i0 = int(t_done * SR)
    L = min(int(4 * SR), n_samples - i0)
    bt = np.arange(L) / SR
    for j, m in enumerate([74, 78, 81, 86]):
        f = note(m)
        s = sum(a * np.sin(2 * np.pi * f * r * bt) * np.exp(-bt * d)
                for r, a, d in ((1, 1, 1.0), (2.0, 0.4, 1.8), (3.01, 0.2, 2.8)))
        dl = int(j * 0.07 * SR)
        s = np.concatenate([np.zeros(dl), s])[:L]
        pan = 0.2 + 0.2 * j
        out[i0:i0 + L, 0] += 0.05 * s * np.cos(pan * np.pi / 2)
        out[i0:i0 + L, 1] += 0.05 * s * np.sin(pan * np.pi / 2)
    fade = np.clip(1 - (t - (t_end - 2.2)) / 2.2, 0, 1)
    return out * fade[:, None] ** 1.5


def write_wav(path, x):
    x = np.tanh(x * 1.2) / np.tanh(1.2)
    x = x / max(np.abs(x).max(), 1e-9) * 0.89
    pcm = (x * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    tiles, pyr, n_base = load_tiles()
    target = load_target()
    mz = Mosaic(target, pyr)
    nodes, init, splits = mz.build()
    n_leaves = len(init) + 3 * len(splits)
    print(f"{len(tiles)} tiles from {n_base} moons, {len(splits)} splits -> {n_leaves} tiles, "
          f"{time.time()-t0:.0f}s")

    S = len(splits)
    if ORDER == "error":
        # worst cell first (the greedy order from build); exponential timing, so the first
        # big splits are slow and readable and the last thousands rush in
        q = np.arange(1, S + 1) / S
        split_time = T_INTRO + T_BUILD * np.log(1 + q * (np.exp(A_EXP) - 1)) / A_EXP
    else:
        split_time, splits = wave_timeline(nodes, splits)

    def paint(canvas, nid):
        x, y, s, i, g = nodes[nid]
        canvas[y * SC:(y + s) * SC, x * SC:(x + s) * SC] = mz.render(i, g, s)

    canvas = np.zeros((CANVAS, CANVAS, 3), np.float32)
    for nid in init:
        paint(canvas, nid)

    hook = text_layer([("every pixel is a moon", 64, (1, 1, 1)),
                       ("wait for it…", 40, (0.78, 0.78, 0.78))], 150)
    count = text_layer([(f"{n_leaves:,} moons", 62, (1, 1, 1)),
                        ("9 NASA photos · not one pixel recolored" if MODE == "raw" else
                         "9 phases · one photo", 38, (0.78, 0.78, 0.78))], 150)
    t_done = split_time[-1]

    # ---- final zoom: pick a 4x4 block of the smallest tiles near the helmet
    parents = {p for p, _ in splits}
    leaves = [nodes[k] for k in range(len(nodes)) if k not in parents]
    g8 = np.full((N // MIN, N // MIN), -1)       # base moon (phase) of each smallest tile
    for x, y, s, i, _ in leaves:
        if s == MIN:
            g8[y // MIN, x // MIN] = i
    # the last frame should show many different phases, not 16 full moons
    best, bx, by = -1e18, 0, 0
    for gy in range(N // MIN - 3):
        for gx in range(N // MIN - 3):
            blk = g8[gy:gy + 4, gx:gx + 4]
            if (blk >= 0).all():
                d = np.hypot(gx * MIN + 2 * MIN - ZOOM_AT[0], gy * MIN + 2 * MIN - ZOOM_AT[1])
                score = len(np.unique(blk)) - d / 60
                if score > best:
                    best, bx, by = score, gx * MIN, gy * MIN
    # pure zoom about a fixed point P so the last window is exactly that block
    P = np.array([bx, by]) / (1 - ZOOM_WIN / N)
    t_z0 = T_INTRO + T_BUILD + T_HOLD
    n_frames = int((t_z0 + T_ZOOM + T_END) * FPS)
    lv = np.array([(x, y, s) for x, y, s, _, _ in leaves], np.float64)

    def zoom_view(t):
        e = smoothstep((t - t_z0) / T_ZOOM)
        e = e * 0.85 + 0.15 * np.clip((t - t_z0) / T_ZOOM, 0, 1)  # never fully stops mid-way
        w = N * (ZOOM_WIN / N) ** e
        x0, y0 = P * (1 - w / N)
        sc = W / w
        if sc <= SC:          # canvas still has enough resolution
            a = lambda v: int(round(v * SC))
            crop = canvas[a(y0):a(y0 + w), a(x0):a(x0 + w)]
            return cv2.resize(crop, (W, W), interpolation=cv2.INTER_AREA)
        out = np.zeros((W, W, 3), np.float32)
        hit = np.nonzero((lv[:, 0] < x0 + w) & (lv[:, 0] + lv[:, 2] > x0) &
                         (lv[:, 1] < y0 + w) & (lv[:, 1] + lv[:, 2] > y0))[0]
        for k in hit:
            x, y, s, i, g = leaves[k]
            X0, X1 = int(round((x - x0) * sc)), int(round((x + s - x0) * sc))
            Y0, Y1 = int(round((y - y0) * sc)), int(round((y + s - y0) * sc))
            tile = cv2.resize(tiles[i], (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA)
            cx0, cy0 = max(X0, 0), max(Y0, 0)
            cx1, cy1 = min(X1, W), min(Y1, W)
            out[cy0:cy1, cx0:cx1] = np.clip(tile[cy0 - Y0:cy1 - Y0, cx0 - X0:cx1 - X0] * g, 0, 1)
        return out

    def frame_at(f, canvas, applied):
        t = f / FPS
        if t >= t_z0:
            img = np.zeros((H, W, 3), np.float32)
            img[IMG_Y:IMG_Y + W] = zoom_view(t)
            composite(img, count, 1 - smoothstep((t - (n_frames / FPS - 0.45)) / 0.4))
            return (np.clip(img, 0, 1) * 255).astype(np.uint8), applied
        # apply finished splits to the persistent canvas
        while applied < S and split_time[applied] <= t:
            for k in splits[applied][1]:
                paint(canvas, k)
            applied += 1
        view = canvas
        # fresh splits: each child grows from 55% to full size inside its own cell (never overlaps)
        j = applied - 1
        fresh = []
        while j >= 0 and t - split_time[j] < POP:
            fresh.append(j)
            j -= 1
        if fresh:
            view = canvas.copy()
            for j in reversed(fresh):
                a = np.clip((t - split_time[j]) / POP, 0, 1)
                k = 0.55 + 0.45 * (1 - (1 - a) ** 3)
                for c in splits[j][1]:
                    x, y, s, i, g = nodes[c]
                    S0 = s * SC
                    view[y * SC:y * SC + S0, x * SC:x * SC + S0] = 0
                    m = max(1, int(round(S0 * k)))
                    o = (S0 - m) // 2
                    tile = cv2.resize(mz.pyr[S0][i], (m, m), interpolation=cv2.INTER_AREA)
                    view[y * SC + o:y * SC + o + m, x * SC + o:x * SC + o + m] = np.clip(tile * g, 0, 1)
        img = np.zeros((H, W, 3), np.float32)
        img[IMG_Y:IMG_Y + W] = cv2.resize(view, (W, W), interpolation=cv2.INTER_AREA)
        composite(img, hook, 1 - smoothstep((t - t_done - 0.1) / 0.35))
        composite(img, count, smoothstep((t - t_done - 0.3) / 0.35))
        return (np.clip(img, 0, 1) * 255).astype(np.uint8), applied

    # ---- audio: one ting per split, plus the pad
    lmax = mz.tlum.max()
    events = []
    for j, (p, kids) in enumerate(splits):
        x, y, s, _, _ = nodes[p]
        b = np.mean([mz.tlum[nodes[k][3]] * np.mean(nodes[k][4]) for k in kids]) / lmax
        events.append((split_time[j], (x + s / 2) / N, s, b))
    t_end = n_frames / FPS
    ns = int(t_end * SR)
    wav = HERE / ("preview.wav" if PREVIEW else "moon_mosaic_audio.wav")
    write_wav(wav, synth_ticks(events, ns) + synth_pad(ns, t_done, t_end))

    out = HERE / ("preview_silent.mp4" if PREVIEW else "moon_mosaic_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    keys = {int(FPS * k) for k in (0.5, 2.5, 4.5, 6.5, 8.0, 10.0, 11.4, 12.2, 13.0)} | {n_frames - 1}
    thumbs = {}
    applied = 0
    for f in range(n_frames):
        fr, applied = frame_at(f, canvas, applied)
        proc.stdin.write(fr.tobytes())
        if f in keys:
            thumbs[f] = fr
            if f == int(FPS * 10.0):
                cv2.imwrite(str(HERE / "preview_final.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    proc.stdin.close()
    proc.wait()
    if PREVIEW:
        sheet = np.concatenate([cv2.resize(thumbs[k], (270, 480), interpolation=cv2.INTER_AREA)
                                for k in sorted(thumbs)], axis=1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        # 1:1 crop of the finished picture, to check the tiles really are moons
        fin = thumbs[int(FPS * 10.0)]
        cv2.imwrite(str(HERE / "preview_zoom.png"),
                    cv2.cvtColor(fin[IMG_Y + 220:IMG_Y + 620, 520:920], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(HERE / "preview_last.png"),
                    cv2.cvtColor(thumbs[n_frames - 1][::2, ::2], cv2.COLOR_RGB2BGR))
        print("zoom block", bx, by)
    final = HERE / ("preview.mp4" if PREVIEW else "moon_mosaic_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(out), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({t_end:.1f}s) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
