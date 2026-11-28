"""00 - Intro reel: balls pour into a circle and become the profile picture (a W).

Same idea as 05: simulate first, then colour each ball by where it ends up (inside the
W -> white, else dark), then re-render. The finished circle is also saved as the
profile picture, so the video literally makes it.

Sound is generated from the simulation: every hard contact is logged (time, x,
strength, radius) and becomes a small plastic "tik", panned by x. A soft pad +
pluck arpeggio sits underneath and resolves on a bell chord when the picture completes.

    python intro.py --preview   # sheet + half-res video with sound
    python intro.py             # full render: intro_reel.mp4 (+ intro_reel_silent.mp4)
"""
import subprocess
import sys
import time
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "05_balls"))
from balls import draw_balls  # noqa: E402  same ball shading as the balls reel

PREVIEW = "--preview" in sys.argv
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

W, H, FPS = 1080, 1920, 30
SUB = 10
DT = 1.0 / (FPS * SUB)
ITERS = 4
G = 1600.0
VMAX = 2000.0
R_MIN, R_MAX = 14.0, 20.0     # same as the profile picture
CX, CY, RC = 540.0, 1010.0, 520.0
N_MAX = 1000
CELL = 2 * R_MAX
GX, GY = int(np.ceil(W / CELL)), int(np.ceil((H + 200) / CELL))

SPEED = 1200.0
PER_ROW = 3
EMIT_EVERY = 10
PRE_ROLL = 0.5
SETTLE = 0.8
FREEZE = 0.6
HOLD = 3.2
DRAIN_OPEN = 1.0
TAIL = 0.4
EV_MIN = 180.0                # px/s velocity change that counts as an audible hit
EV_COOL = 0.045               # s, per ball


# ----------------------------------------------------------------------------- physics
@nb.njit(cache=True)
def substep(pos, prev, pred, rad, state, n, damp, hole, head, nxt, t, cool, ev, ev_n):
    vm = VMAX * DT
    for i in range(n):
        if state[i] == 0:
            continue
        vx = (pos[i, 0] - prev[i, 0]) * damp
        vy = (pos[i, 1] - prev[i, 1]) * damp
        sp = np.sqrt(vx * vx + vy * vy)
        if sp > vm:
            vx *= vm / sp
            vy *= vm / sp
        prev[i, 0] = pos[i, 0]
        prev[i, 1] = pos[i, 1]
        pos[i, 0] += vx
        pos[i, 1] += vy + G * DT * DT
        pred[i, 0] = pos[i, 0]
        pred[i, 1] = pos[i, 1]

    for _ in range(ITERS):
        head[:] = -1
        for i in range(n):
            if state[i] == 0:
                continue
            cx = min(max(int(pos[i, 0] / CELL), 0), GX - 1)
            cy = min(max(int(pos[i, 1] / CELL), 0), GY - 1)
            c = cy * GX + cx
            nxt[i] = head[c]
            head[c] = i
        for i in range(n):
            if state[i] == 0:
                continue
            cx = min(max(int(pos[i, 0] / CELL), 0), GX - 1)
            cy = min(max(int(pos[i, 1] / CELL), 0), GY - 1)
            for oy in range(-1, 2):
                yy = cy + oy
                if yy < 0 or yy >= GY:
                    continue
                for ox in range(-1, 2):
                    xx = cx + ox
                    if xx < 0 or xx >= GX:
                        continue
                    j = head[yy * GX + xx]
                    while j != -1:
                        if j > i:
                            dx = pos[i, 0] - pos[j, 0]
                            dy = pos[i, 1] - pos[j, 1]
                            rr = rad[i] + rad[j]
                            d2 = dx * dx + dy * dy
                            if d2 < rr * rr and d2 > 1e-9:
                                d = np.sqrt(d2)
                                k = 0.5 * (rr - d) / d
                                pos[i, 0] += dx * k
                                pos[i, 1] += dy * k
                                pos[j, 0] -= dx * k
                                pos[j, 1] -= dy * k
                        j = nxt[j]
        # circular container (state 1); falling-out balls (state 2) are free
        for i in range(n):
            if state[i] != 1:
                continue
            dx = pos[i, 0] - CX
            dy = pos[i, 1] - CY
            d = np.sqrt(dx * dx + dy * dy)
            lim = RC - rad[i]
            if d > lim:
                in_hole = hole > 0 and dy > 0 and abs(dx) < hole
                if in_hole:
                    if d > RC + rad[i]:
                        state[i] = 2
                else:
                    pos[i, 0] = CX + dx / d * lim
                    pos[i, 1] = CY + dy / d * lim

    for i in range(n):
        if state[i] == 0:
            continue
        if pos[i, 1] > H + 3 * R_MAX:
            state[i] = 0
            continue
        # hit = how much the constraints changed this ball's velocity
        cx = (pos[i, 0] - pred[i, 0]) / DT
        cy = (pos[i, 1] - pred[i, 1]) / DT
        s = np.sqrt(cx * cx + cy * cy)
        if s > EV_MIN and t - cool[i] > EV_COOL and ev_n[0] < ev.shape[0]:
            k = ev_n[0]
            ev[k, 0] = t
            ev[k, 1] = pos[i, 0]
            ev[k, 2] = s
            ev[k, 3] = rad[i]
            ev_n[0] += 1
            cool[i] = t


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def simulate():
    rng = np.random.default_rng(4)
    pos = np.zeros((N_MAX, 2))
    prev = np.zeros((N_MAX, 2))
    pred = np.zeros((N_MAX, 2))
    rad = rng.uniform(R_MIN, R_MAX, N_MAX)
    state = np.zeros(N_MAX, np.int64)
    head = np.empty(GX * GY, np.int64)
    nxt = np.empty(N_MAX, np.int64)
    cool = np.full(N_MAX, -1.0)
    ev = np.zeros((400000, 4))
    ev_n = np.zeros(1, np.int64)

    pre = int(round(PRE_ROLL * FPS))
    n, f, step_i = 0, 0, 0
    blocked_since = None
    t_last = None
    marks = {}
    frames, states = [], []
    while True:
        t = f / FPS
        damp, hole = 0.999, 0.0
        if t_last is not None:
            ts = t - t_last
            if ts >= SETTLE:
                damp = 0.96
            if "full" not in marks and ts >= SETTLE + FREEZE:
                marks["full"] = f
            if "full" in marks and f >= marks["full"] + int(HOLD * FPS):
                marks.setdefault("drain", f)
                damp = 0.999
                hole = 30 + smoothstep((f - marks["drain"]) / (DRAIN_OPEN * FPS)) * (RC + 40)
        for s in range(SUB):
            ts_ = step_i * DT
            if t_last is None and step_i % EMIT_EVERY == 0:
                emitted = 0
                # two swaying nozzles just inside the top of the circle
                for k in range(2):
                    x = CX + (-1) ** k * 70 + 90 * np.sin(2 * np.pi * 0.31 * ts_ + 2.0 * k)
                    y = CY - RC + 3.2 * R_MAX
                    th = 0.45 * np.sin(2 * np.pi * 0.43 * ts_ + 1.7 * k)
                    d = np.array([np.sin(th), np.cos(th)])
                    p = np.array([np.cos(th), -np.sin(th)])
                    for b in range(PER_ROW):
                        if n >= N_MAX:
                            break
                        q = np.array([x, y]) + (b - (PER_ROW - 1) / 2) * 2.05 * R_MAX * p
                        if np.hypot(*(q - [CX, CY])) > RC - rad[n]:
                            continue
                        if n and (np.hypot(*(pos[:n] - q).T) < (rad[:n] + rad[n]) * 0.95).any():
                            continue
                        pos[n] = q
                        prev[n] = q - SPEED * d * DT
                        state[n] = 1
                        n += 1
                        emitted += 1
                if emitted == 0 and n > 50:
                    blocked_since = ts_ if blocked_since is None else blocked_since
                    if ts_ - blocked_since > 0.35:
                        t_last = t
                else:
                    blocked_since = None
                if n >= N_MAX:
                    t_last = t
            substep(pos, prev, pred, rad, state, n, damp, hole, head, nxt,
                    ts_ - PRE_ROLL, cool, ev, ev_n)
            step_i += 1
        if f >= pre:
            frames.append(pos[:N_MAX].astype(np.float32).copy())
            states.append(state.copy())
        if "drain" in marks and not state[:n].any():
            marks.setdefault("empty", f)
            if f >= marks["empty"] + int(TAIL * FPS):
                break
        f += 1
    marks = {k: v - pre for k, v in marks.items()}
    marks["pour_end"] = int(round(t_last * FPS)) - pre
    events = ev[:ev_n[0]]
    events = events[events[:, 0] >= 0]
    return np.stack(frames), np.stack(states) > 0, rad.astype(np.float32), n, marks, events


# ----------------------------------------------------------------------------- colour
def w_colours(P, rad, n):
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype("C:/Windows/Fonts/seguibl.ttf", 720)
    bb = dr.textbbox((0, 0), "W", font=font)
    dr.text((CX - (bb[0] + bb[2]) / 2, CY - (bb[1] + bb[3]) / 2 + 10), "W", font=font, fill=255)
    mask = np.asarray(im).astype(np.float32) / 255
    yy, xx = np.mgrid[-R_MAX:R_MAX + 1, -R_MAX:R_MAX + 1]
    cov = np.zeros(len(P))
    for i in range(n):
        disk = xx ** 2 + yy ** 2 <= rad[i] ** 2
        ys = np.clip((P[i, 1] + yy[disk]).astype(int), 0, H - 1)
        xs = np.clip((P[i, 0] + xx[disk]).astype(int), 0, W - 1)
        cov[i] = mask[ys, xs].mean()
    lit = (cov > 0.45).astype(np.float32)[:, None]
    rng = np.random.default_rng(8)
    dark = np.array([38, 38, 42], np.float32) * rng.uniform(0.8, 1.2, (len(P), 1))
    # same palette as profile/profile_w_color.png (the profile picture in use)
    pal = np.array([[232, 60, 50], [60, 130, 230], [245, 170, 70], [240, 238, 232]], np.float32)
    pick = pal[rng.choice(len(pal), len(P), p=[0.3, 0.3, 0.2, 0.2])]
    return (dark * (1 - lit) + pick * lit).astype(np.float32), int(lit.sum())


# ----------------------------------------------------------------------------- text
def text_layer(lines, y0):
    im = Image.new("RGBA", (W, 460), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    y = y0
    for txt, size, rgb in lines:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size)
        bb = dr.textbbox((0, 0), txt, font=font)
        dr.text(((W - (bb[2] - bb[0])) / 2 - bb[0], y - bb[1]), txt, font=font, fill=rgb + (255,))
        y += (bb[3] - bb[1]) + 22
    a = np.asarray(im).astype(np.float32) / 255
    return a[..., :3] * 255, a[..., 3]


def composite_text(frame, layer, alpha):
    if alpha <= 0:
        return
    rgb, a = layer
    reg = frame[:rgb.shape[0]]
    reg[:] = reg * (1 - a[..., None] * alpha) + rgb * (a[..., None] * alpha)


# ----------------------------------------------------------------------------- audio
SR = 48000


def env_exp(n, decay):
    return np.exp(-np.arange(n) / SR * decay)


def tik_bank(rng):
    """Small hard-plastic ball clicks at several pitches."""
    bank = []
    L = int(0.06 * SR)
    t = np.arange(L) / SR
    for f0 in np.geomspace(1500, 4200, 10):
        s = np.zeros(L)
        for ratio, amp in ((1.0, 1.0), (2.32, 0.45), (4.1, 0.2)):
            s += amp * np.sin(2 * np.pi * f0 * ratio * t + rng.uniform(0, 6.28)) * np.exp(-t * (70 + 25 * ratio))
        s += 0.35 * rng.standard_normal(L) * np.exp(-t * 900)
        bank.append(s / np.abs(s).max())
    return bank


def synth_hits(events, n_samples):
    rng = np.random.default_rng(2)
    bank = tik_bank(rng)
    out = np.zeros((n_samples, 2))
    s_ref = np.percentile(events[:, 2], 97) if len(events) else 1
    for t, x, s, r in events:
        g = min(s / s_ref, 1.0) ** 1.3 * 0.22
        if g < 0.004:
            continue
        # smaller ball -> higher pitch, plus a little randomness
        k = int(np.clip((R_MAX - r) / (R_MAX - R_MIN) * 7 + rng.integers(0, 3), 0, 9))
        clip = bank[k]
        i0 = int((t + rng.uniform(0, DT)) * SR)
        if i0 < 0 or i0 >= n_samples:
            continue
        seg = clip[: n_samples - i0]
        pan = np.clip(x / W, 0, 1)
        out[i0:i0 + len(seg), 0] += seg * g * np.cos(pan * np.pi / 2)
        out[i0:i0 + len(seg), 1] += seg * g * np.sin(pan * np.pi / 2)
    return out


def note(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def synth_music(n_samples, t_full, t_drain, t_end):
    """Soft pad + pluck arpeggio in D major, resolving on a bell chord at t_full."""
    rng = np.random.default_rng(5)
    t = np.arange(n_samples) / SR
    out = np.zeros((n_samples, 2))
    bars = max(2, round(t_full / 2.2))
    bar = t_full / bars                                  # completion lands on a downbeat
    chords = [[50, 57, 62, 66, 69, 73],                  # Dmaj7
              [47, 54, 59, 62, 66, 69],                  # Bm7
              [43, 50, 55, 59, 62, 66],                  # Gmaj7
              [45, 52, 57, 61, 64, 69]]                  # A
    # pad
    for b in range(int(np.ceil(t_end / bar)) + 1):
        ch = chords[b % 4] if (b + 1) * bar <= t_full + 1e-6 else chords[0]
        a0, a1 = b * bar, (b + 1) * bar
        i0, i1 = int(max(a0 - 0.3, 0) * SR), min(int((a1 + 0.6) * SR), n_samples)
        if i0 >= n_samples:
            break
        tt = t[i0:i1]
        env = np.clip((tt - (a0 - 0.3)) / 0.5, 0, 1) * np.clip(((a1 + 0.6) - tt) / 0.6, 0, 1)
        for m in ch[:4]:
            for det, side in ((-0.12, 0), (0.12, 1)):
                f = note(m) * 2 ** (det / 12)
                out[i0:i1, side] += 0.018 * env * (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt))
    # pluck arpeggio, 8th notes
    step = bar / 8
    k = 0
    while k * step < t_drain + bar:
        a = k * step
        b = int(a // bar)
        ch = chords[b % 4] if a < t_full - 1e-6 else chords[0]
        m = ch[[2, 3, 4, 5, 4, 3, 2, 4][k % 8]] + 12
        L = int(0.5 * SR)
        i0 = int(a * SR)
        if i0 >= n_samples:
            break
        seg_t = np.arange(min(L, n_samples - i0)) / SR
        f = note(m)
        s = (np.sin(2 * np.pi * f * seg_t) + 0.3 * np.sin(4 * np.pi * f * seg_t)) * np.exp(-seg_t * 7)
        build = 0.35 + 0.65 * smoothstep(a / t_full)
        pan = 0.5 + 0.3 * np.sin(k * 1.3)
        g = 0.05 * build * rng.uniform(0.8, 1.0)
        out[i0:i0 + len(s), 0] += s * g * np.cos(pan * np.pi / 2)
        out[i0:i0 + len(s), 1] += s * g * np.sin(pan * np.pi / 2)
        k += 1
    # bell chord at completion
    i0 = int(t_full * SR)
    L = min(int(3.5 * SR), n_samples - i0)
    bt = np.arange(L) / SR
    for j, m in enumerate([74, 78, 81, 86]):
        f = note(m)
        s = np.zeros(L)
        for ratio, amp, dec in ((1, 1, 1.2), (2.0, 0.4, 2.0), (3.01, 0.2, 3.0), (4.2, 0.12, 4.5)):
            s += amp * np.sin(2 * np.pi * f * ratio * bt) * np.exp(-bt * dec)
        d = int(j * 0.06 * SR)
        s = np.concatenate([np.zeros(d), s])[:L]
        pan = 0.2 + 0.2 * j
        out[i0:i0 + L, 0] += 0.045 * s * np.cos(pan * np.pi / 2)
        out[i0:i0 + L, 1] += 0.045 * s * np.sin(pan * np.pi / 2)
    # fade everything out over the drain
    fade = np.clip(1 - (t - t_drain - 0.3) / (t_end - t_drain - 0.3), 0, 1)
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
    frames, alive, rad, n, marks, events = simulate()
    full, drain = marks["full"], marks["drain"]
    print(f"sim: {n} balls, {len(frames)} frames ({len(frames)/FPS:.1f}s), "
          f"{len(events)} hits, {time.time()-t0:.0f}s, marks={marks}")
    col, n_w = w_colours(frames[full].astype(np.float64), rad, n)
    print(f"{n_w} balls in the W")

    hook = text_layer([("making my profile picture", 60, (255, 255, 255)),
                       (f"{n} balls  ·  one physics engine", 36, (200, 200, 200))], 170)
    hello = text_layer([("hi, I'm Won", 78, (255, 255, 255)),
                        ("I rebuild photos with code", 42, (225, 225, 225)),
                        ("balls · dominoes · ASCII · triangles", 32, (160, 160, 160))], 150)
    fade = 0.3 * FPS

    def frame_at(i, text=True):
        img = np.zeros((H, W, 3), np.float32)
        cv2.circle(img, (int(CX), int(CY)), int(RC + 6), (34, 34, 38), 3, cv2.LINE_AA)
        draw_balls(img, frames[i], rad, col, alive[i])
        if text:
            a_hook = 1 - smoothstep((i - (full - fade)) / fade)
            a_hi = smoothstep((i - full) / fade) * (1 - smoothstep((i - drain - 0.6 * FPS) / fade))
            composite_text(img, hook, a_hook)
            composite_text(img, hello, a_hi)
        return np.clip(img, 0, 255).astype(np.uint8)

    # the profile picture = the finished circle, no text
    pf = frame_at(full + int(0.5 * FPS), text=False)
    y0 = int(CY - W / 2)
    cv2.imwrite(str(HERE / "profile_from_video.png"), cv2.cvtColor(pf[y0:y0 + W], cv2.COLOR_RGB2BGR))

    # audio
    t_full, t_drain, t_end = full / FPS, drain / FPS, len(frames) / FPS
    ns = int(t_end * SR)
    mix = synth_hits(events, ns) + synth_music(ns, t_full, t_drain, t_end)
    wav = HERE / ("preview.wav" if PREVIEW else "intro_audio.wav")
    write_wav(wav, mix)

    if PREVIEW:
        keys = [0, 15, 45, 90, marks["pour_end"], full + 15, drain + 15, drain + 30]
        thumbs = [cv2.resize(frame_at(min(k, len(frames) - 1)), (270, 480), interpolation=cv2.INTER_AREA)
                  for k in keys]
        cv2.imwrite(str(HERE / "preview_sheet.png"),
                    cv2.cvtColor(np.concatenate(thumbs, axis=1), cv2.COLOR_RGB2BGR))
        print("keys (s):", [round(k / FPS, 2) for k in keys])

    silent = HERE / ("preview_silent.mp4" if PREVIEW else "intro_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(len(frames)):
        proc.stdin.write(frame_at(i).tobytes())
    proc.stdin.close()
    proc.wait()

    out = HERE / ("preview.mp4" if PREVIEW else "intro_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(out)], check=True)
    print(f"wrote {out.name} ({t_end:.1f}s) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
