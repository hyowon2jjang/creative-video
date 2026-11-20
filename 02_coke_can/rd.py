"""Gray-Scott reaction-diffusion core.

  dU/dt = Du ∇²U - U V² + f (1 - U)
  dV/dt = Dv ∇²V + U V² - (f + k) V

f (feed) and k (kill) may be scalars or per-pixel maps.
"""
import numpy as np
import cv2

DU, DV, DT = 1.0, 0.5, 1.0
# 3x3 Laplacian (Karl Sims weights)
LAP = np.array([[0.05, 0.2, 0.05],
                [0.2, -1.0, 0.2],
                [0.05, 0.2, 0.05]], np.float32)


def lap(a):
    return cv2.filter2D(a, -1, LAP, borderType=cv2.BORDER_REFLECT)


def init_state(h, w, n_seeds=40, seed_r=3, rng=None, density=None):
    """U=1, V=0 everywhere, plus small square seeds of V.
    density: optional map in [0,1]; seeds are placed preferentially where it is high."""
    rng = rng or np.random.default_rng(0)
    U = np.ones((h, w), np.float32)
    V = np.zeros((h, w), np.float32)
    if density is None:
        ys = rng.integers(0, h, n_seeds)
        xs = rng.integers(0, w, n_seeds)
    else:
        p = density.ravel().astype(np.float64) + 1e-6
        idx = rng.choice(h * w, n_seeds, p=p / p.sum())
        ys, xs = np.divmod(idx, w)
    for y, x in zip(ys, xs):
        U[max(y - seed_r, 0):y + seed_r, max(x - seed_r, 0):x + seed_r] = 0.5
        V[max(y - seed_r, 0):y + seed_r, max(x - seed_r, 0):x + seed_r] = 0.25
    V += rng.uniform(0, 0.01, V.shape).astype(np.float32)
    return U, V


_buf = {}


def step(U, V, f, k, n=1):
    """In-place Euler steps (DT = 1, DU = 1, DV = 0.5), reusing scratch buffers."""
    assert DT == 1.0 and DU == 1.0 and DV == 0.5
    key = U.shape
    if key not in _buf:
        _buf[key] = [np.empty_like(U) for _ in range(3)]
    uvv, lp, tmp = _buf[key]
    fk = np.asarray(f + k, np.float32)
    f = np.asarray(f, np.float32)
    for i in range(n):
        np.multiply(V, V, out=uvv)
        np.multiply(uvv, U, out=uvv)                   # U V^2
        cv2.filter2D(U, -1, LAP, dst=lp, borderType=cv2.BORDER_REFLECT)
        np.multiply(f, U, out=tmp)
        U += lp
        U -= uvv
        U -= tmp
        U += f                                         # U += lapU - UV^2 + f(1-U)
        cv2.filter2D(V, -1, LAP, dst=lp, borderType=cv2.BORDER_REFLECT)
        np.multiply(fk, V, out=tmp)
        lp *= 0.5
        V += lp
        V += uvv
        V -= tmp                                       # V += 0.5 lapV + UV^2 - (f+k)V
        # flush near-zero V every step: diffusion keeps spreading ever-smaller values into
        # dead regions, and once they underflow into denormals float maths gets ~30x slower
        np.copyto(V, 0.0, where=V < 1e-8)
    return U, V
