"""Step 1: one still frame -- night-street bokeh behind fogged glass, a few droplets acting as lenses."""
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
VW, VH = 1080, 1920
rng = np.random.default_rng(4)

# ---- background: procedural night street bokeh ----------------------------------------
PALETTE = np.array([            # RGB light colours
    (255, 170, 70),   # sodium street lamp
    (255, 200, 120),  # warm window
    (255, 120, 150),  # pink sign
    (120, 200, 255),  # cool sign
    (255, 80, 60),    # tail light
    (90, 255, 160),   # traffic green
], np.float32) / 255
WEIGHTS = np.array([0.34, 0.22, 0.12, 0.12, 0.12, 0.08])

N_LIGHTS = 140
L_POS = np.column_stack([rng.uniform(-0.05, 1.05, N_LIGHTS) * VW,
                         np.clip(rng.normal(0.62, 0.17, N_LIGHTS), 0.05, 1.0) * VH])
L_COL = PALETTE[rng.choice(len(PALETTE), N_LIGHTS, p=WEIGHTS)]
L_SIZE = rng.uniform(0.4, 1.0, N_LIGHTS) ** 2          # mostly small, a few big
L_INT = rng.uniform(0.25, 0.9, N_LIGHTS)


def background(defocus):
    """defocus: bokeh disc radius scale (px for the biggest light)."""
    yy = np.linspace(0, 1, VH)[:, None, None]
    sky = np.array([0.02, 0.03, 0.07]) * (1 - yy) + np.array([0.07, 0.05, 0.07]) * yy   # navy -> warm haze
    img = np.broadcast_to(sky, (VH, VW, 3)).astype(np.float32).copy()
    acc = np.zeros_like(img)
    for (x, y), c, s, a in zip(L_POS, L_COL, L_SIZE, L_INT):
        r = max(2.0, defocus * (0.25 + s))
        x0, x1 = int(max(x - r - 3, 0)), int(min(x + r + 4, VW))
        y0, y1 = int(max(y - r - 3, 0)), int(min(y + r + 4, VH))
        if x1 <= x0 or y1 <= y0:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(gx - x, gy - y) / r
        disc = np.clip((1 - d) * r / 1.5, 0, 1)                       # soft-edged disc
        ring = np.exp(-((d - 0.92) / 0.08) ** 2) * 0.35                # brighter rim, like real bokeh
        acc[y0:y1, x0:x1] += (disc * (0.75 + ring))[..., None] * c * a * 0.55
    img += acc
    # gentle glow from the lights
    img += cv2.GaussianBlur(acc, (0, 0), defocus * 0.8 + 6) * 0.6
    return img


BG_FOG = cv2.GaussianBlur(background(70), (0, 0), 6)    # seen through the condensation
BG_CLEAR = background(45)                               # seen through clean glass
BG_LENS = cv2.GaussianBlur(background(55), (0, 0), 4)  # seen inside drops (wide field, averaged)

# ---- droplets: height map -> normals -> refraction -----------------------------------
H = np.zeros((VH, VW), np.float32)        # height
R = np.zeros((VH, VW), np.float32)        # radius of the drop owning the pixel


def stamp(cx, cy, r, stretch=1.0):
    """Sphere-cap drop; stretch > 1 elongates it downward (a sliding drop)."""
    ry = r * stretch
    x0, x1 = int(max(cx - r - 2, 0)), int(min(cx + r + 3, VW))
    y0, y1 = int(max(cy - r - 2, 0)), int(min(cy + ry + 3, VH))
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dy = np.where(gy > cy, (gy - cy) / ry, (gy - cy) / r)
    rho2 = ((gx - cx) / r) ** 2 + dy ** 2
    h = r * np.sqrt(np.clip(1 - rho2, 0, 1))
    sub = H[y0:y1, x0:x1]
    win = h > sub
    sub[win] = h[win]
    R[y0:y1, x0:x1][win] = r


# a scatter of mist, some medium drops, a few big / sliding ones
for _ in range(2600):
    stamp(rng.uniform(0, VW), rng.uniform(0, VH), rng.uniform(1.2, 3.5))
for _ in range(220):
    stamp(rng.uniform(0, VW), rng.uniform(0, VH), rng.uniform(5, 13))
for _ in range(14):
    stamp(rng.uniform(80, VW - 80), rng.uniform(150, VH - 300), rng.uniform(18, 32), rng.uniform(1.0, 1.5))
# one clean trail left by a slid drop
TRAIL = np.zeros((VH, VW), np.float32)
tx = 640 + np.cumsum(rng.normal(0, 1.2, VH))
for y in range(300, 1350):
    cv2.circle(TRAIL, (int(tx[y]), y), 15, 1, -1)
for y in range(320, 1330, 37):
    stamp(tx[y] + rng.normal(0, 3), y + rng.uniform(-8, 8), rng.uniform(2.5, 6))
stamp(tx[1360], 1365, 30, 1.45)

Hs = cv2.GaussianBlur(H, (0, 0), 0.8)
gx = cv2.Sobel(Hs, cv2.CV_32F, 1, 0, ksize=3) / 8
gy = cv2.Sobel(Hs, cv2.CV_32F, 0, 1, ksize=3) / 8
norm = np.sqrt(1 + gx * gx + gy * gy)
nx, ny, nz = -gx / norm, -gy / norm, 1 / norm
inside = (H > 0.15).astype(np.float32)
inside_s = cv2.GaussianBlur(inside, (0, 0), 0.7)

# refraction: a drop is a little lens -> sample the clear background, inverted and shrunk
K = 3.5
yy, xx = np.mgrid[0:VH, 0:VW].astype(np.float32)
map_x = xx + nx * K * R
map_y = yy + ny * K * R
refr = cv2.remap(BG_LENS, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# shading: dark rim where the surface is steep, specular highlight toward the top-left
steep = 1 - nz
rim = np.clip((steep - 0.55) * 3, 0, 1) * np.clip((R - 4) / 10, 0, 1)   # thin dark edge, big drops only
L = np.array([-0.35, -0.6, 0.72]); L /= np.linalg.norm(L)
spec = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1) ** 60 * inside
drop = (refr * 1.5 + 0.04) * (1 - 0.6 * rim[..., None]) + spec[..., None] * 0.8

# glass: fogged everywhere except the trail (and right under drops)
fog = 1 - np.clip(cv2.GaussianBlur(TRAIL, (0, 0), 6), 0, 1)
FOG_TINT = np.array([0.035, 0.04, 0.05], np.float32)
glass = (BG_CLEAR * 1.1 + 0.015) * (1 - fog[..., None]) + (BG_FOG * 0.8 + FOG_TINT) * fog[..., None]
out = glass * (1 - inside_s[..., None]) + drop * inside_s[..., None]

out = np.clip(out, 0, 1) ** (1 / 1.1)
img = (out * 255).astype(np.uint8)
cv2.imwrite(str(HERE / "preview_still.png"),
            cv2.cvtColor(cv2.resize(img, (540, 960), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
cv2.imwrite(str(HERE / "preview_still_zoom.png"), cv2.cvtColor(img[1050:1550, 380:980], cv2.COLOR_RGB2BGR))
print("saved")
