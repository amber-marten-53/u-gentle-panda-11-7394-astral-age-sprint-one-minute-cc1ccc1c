#!/usr/bin/env python3
"""Generate 'Astral Age' - an original 80s New Age space-magic pilot.

Every pixel and every sample is synthesised here: no stock art, footage,
samples or external media. Requires numpy and ffmpeg on the build machine.
Run: python3 generate.py [outdir]
"""
import math, os, subprocess, sys, wave
import numpy as np

W, H = 540, 960          # render size; upscaled to 1080x1920 by ffmpeg
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/astral"
os.makedirs(OUT, exist_ok=True)
rng_global = np.random.default_rng(1987)

# ---------- small imaging toolkit ----------
def resize(a, nh, nw):
    h, w = a.shape[:2]
    y = np.linspace(0, h - 1, nh); x = np.linspace(0, w - 1, nw)
    y0 = np.floor(y).astype(int); y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.floor(x).astype(int); x1 = np.minimum(x0 + 1, w - 1)
    wy = (y - y0).reshape((nh,) + (1,) * (a.ndim - 1))
    wx = (x - x0).reshape((1, nw) + (1,) * (a.ndim - 2))
    a00 = a[y0][:, x0]; a01 = a[y0][:, x1]
    a10 = a[y1][:, x0]; a11 = a[y1][:, x1]
    return (a00 * (1 - wy) * (1 - wx) + a01 * (1 - wy) * wx +
            a10 * wy * (1 - wx) + a11 * wy * wx)

def blur(a, passes=3):
    for _ in range(passes):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) +
             np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5.0
    return a

def add_glow(img, mask, color, gain=1.0, soft=3):
    g = blur(mask.astype(np.float64), soft)
    img += np.asarray(color, float).reshape(1, 1, 3) * (g * gain)[..., None]

def stars(img, n, seed, color=(1, 1, 1), bright=1.0, ymax=None):
    r = np.random.default_rng(seed)
    ys = r.integers(0, H if ymax is None else ymax, n)
    xs = r.integers(0, W, n)
    m = np.zeros((H, W))
    m[ys, xs] = r.uniform(0.3, 1.0, n) ** 2 * bright
    img += np.asarray(color).reshape(1, 1, 3) * m[..., None]
    add_glow(img, m, color, 0.55, 2)

def nebula(img, seed, c1, c2, strength=0.55, scale=26):
    r = np.random.default_rng(seed)
    hh, ww = H // scale + 2, W // scale + 2
    base = r.random((hh, ww))
    base = (base + np.roll(base, 1, 0) + np.roll(base, 1, 1) + np.roll(base, -1, 0)) / 4
    n = resize(base, H, W)
    n2 = resize(r.random((hh, ww)), H, W)
    n = np.clip((n - 0.35) * 1.8, 0, 1) * 0.75 + n2 * 0.35
    n = blur(n, 4)
    n = np.clip(n * n * 1.7, 0, 1)
    img += (np.asarray(c1).reshape(1, 1, 3) * n[..., None] * strength)
    img += (np.asarray(c2).reshape(1, 1, 3) * (n ** 2.2)[..., None] * strength * 0.9)

def vgrad(top, bottom, curve=0.9):
    t = np.linspace(0, 1, H).reshape(H, 1, 1) ** curve
    return (np.asarray(top).reshape(1, 1, 3) * (1 - t) +
            np.asarray(bottom).reshape(1, 1, 3) * t) + np.zeros((H, W, 3))

def line_mask(pts, width=2, samples=280):
    m = np.zeros((H, W))
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        ts = np.linspace(0, 1, samples)
        xs = np.clip((x0 + (x1 - x0) * ts).astype(int), 0, W - 1)
        ys = np.clip((y0 + (y1 - y0) * ts).astype(int), 0, H - 1)
        for dx in range(-width, width + 1):
            for dy in range(-width, width + 1):
                if dx * dx + dy * dy <= width * width:
                    m[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)] = 1
    return m

def poly_mask(pts):
    m = np.zeros((H, W))
    pts = np.asarray(pts, float)
    ymin, ymax = int(max(0, np.floor(pts[:, 1].min()))), int(min(H - 1, np.ceil(pts[:, 1].max())))
    for y in range(ymin, ymax + 1):
        xs = []
        for i in range(len(pts)):
            x0, y0 = pts[i]; x1, y1 = pts[(i + 1) % len(pts)]
            if (y0 <= y < y1) or (y1 <= y < y0):
                xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        xs.sort()
        for a, b in zip(xs[0::2], xs[1::2]):
            m[y, max(0, int(a)):min(W, int(math.ceil(b)))] = 1
    return m

def add_poly(img, pts, color, alpha=1.0, glow=0.0, gcolor=None):
    m = poly_mask(pts)
    img[:] = img * (1 - m[..., None] * alpha) + np.asarray(color).reshape(1, 1, 3) * (m[..., None] * alpha)
    if glow:
        add_glow(img, m, gcolor or color, glow, 5)

def circle_mask(cx, cy, r, w=1.0):
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return np.clip(1 - np.abs(d - r) / max(0.8, w), 0, 1)

def disk_mask(cx, cy, r):
    yy, xx = np.mgrid[0:H, 0:W]
    return (np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) <= r).astype(float)

def planet(img, cx, cy, r, base, ring=True, tilt=-0.32, ringscale=1.9, front=True):
    yy, xx = np.mgrid[0:H, 0:W]
    dx, dy = (xx - cx) / r, (yy - cy) / r
    d = np.sqrt(dx * dx + dy * dy)
    inside = d <= 1
    shade = np.clip(1.05 - 0.28 * (dx + 0.55) ** 2 - 0.45 * (dy + 0.15) ** 2, 0.18, 1.1)
    col = np.asarray(base).reshape(1, 1, 3) * shade[..., None]
    rim = np.exp(-((d - 1.0) / 0.035) ** 2) * 0.85
    col += np.asarray((1.0, 0.85, 0.95)).reshape(1, 1, 3) * rim[..., None]
    img[:] = img * (1 - inside[..., None]) + col * inside[..., None]
    if ring:
        ca, sa = math.cos(tilt), math.sin(tilt)
        u = ((xx - cx) * ca + (yy - cy) * sa) / (r * ringscale)
        v = (-(xx - cx) * sa + (yy - cy) * ca) / (r * ringscale * 0.27)
        rd = np.sqrt(u * u + v * v)
        band = np.clip(1 - np.abs(rd - 1.0) / 0.10, 0, 1)
        band *= np.clip(0.55 + 0.45 * np.cos(u * 9), 0, 1)
        frontm = band * (yy > cy) if front else band
        backm = band * (yy <= cy)
        for mm, aa in ((backm, 0.45), (frontm, 0.8)):
            img[:] = img * (1 - mm[..., None] * aa) + np.asarray((0.95, 0.82, 0.98)).reshape(1, 1, 3) * (mm[..., None] * aa)
        add_glow(img, band * 0.4, (1.0, 0.7, 0.95), 0.5, 4)

def sigil(img, cx, cy, r, color, rot=0.0, n=7, alpha=0.9):
    m = circle_mask(cx, cy, r, 1.2) + circle_mask(cx, cy, r * 0.72, 1.0) * 0.8
    pts = []
    for k in range(n + 1):
        a = rot + k * 2 * math.pi / n
        pts.append((cx + math.cos(a) * r * 0.94, cy + math.sin(a) * r * 0.94))
    m += line_mask(pts, 1, 120) * 0.9
    for k in range(24):
        a = rot + k * math.pi / 12
        m += line_mask([(cx + math.cos(a) * r * 0.78, cy + math.sin(a) * r * 0.78),
                        (cx + math.cos(a) * r * 0.9, cy + math.sin(a) * r * 0.9)], 0, 10) * 0.7
    m = np.clip(m, 0, 1)
    img[:] = img * (1 - m[..., None] * alpha) + np.asarray(color).reshape(1, 1, 3) * (m[..., None] * alpha)
    add_glow(img, m, color, 1.2, 5)

def traveller(img, x, feet, s, rim=(0.35, 1.0, 0.95), staff=True, eyes=True, cape=1.0):
    robe = [(x - 0.52 * s, feet), (x + 0.52 * s, feet), (x + 0.40 * s, feet - 1.25 * s),
            (x + 0.26 * s, feet - 1.75 * s), (x + 0.16 * s, feet - 2.08 * s),
            (x - 0.16 * s, feet - 2.08 * s), (x - 0.26 * s, feet - 1.75 * s),
            (x - 0.40 * s, feet - 1.25 * s)]
    hood = [(x - 0.25 * s, feet - 1.98 * s), (x - 0.10 * s, feet - 2.52 * s),
            (x + 0.06 * s, feet - 2.56 * s), (x + 0.24 * s, feet - 2.00 * s),
            (x + 0.10 * s, feet - 2.12 * s), (x - 0.10 * s, feet - 2.12 * s)]
    m = poly_mask(robe) + poly_mask(hood)
    m = np.clip(m, 0, 1)
    edge = np.clip(blur(m, 3) - m * 0.65, 0, 1)
    img[:] = img * (1 - m[..., None] * 0.97) + np.asarray((0.015, 0.017, 0.035)).reshape(1, 1, 3) * (m[..., None] * 0.97)
    add_glow(img, edge, rim, 1.5, 4)
    add_glow(img, poly_mask([(x - 0.16 * s, feet - 2.55 * s), (x + 0.16 * s, feet - 2.55 * s),
                             (x + 0.10 * s, feet - 2.1 * s), (x - 0.10 * s, feet - 2.1 * s)]) * 0.5,
             rim, 0.7, 5)
    if eyes:
        for ex in (-0.055, 0.055):
            add_glow(img, disk_mask(x + ex * s, feet - 2.27 * s, max(1.0, 0.018 * s)), (0.6, 1.0, 1.0), 2.4, 2)
    if staff:
        sx0, sy0 = x + 0.46 * s, feet - 1.35 * s
        sx1, sy1 = x + 0.58 * s, feet - 2.9 * s
        sm = line_mask([(sx0, sy0), (sx1, sy1)], 1, 80)
        img[:] = img * (1 - sm[..., None] * 0.9) + np.asarray((0.05, 0.06, 0.09)) * (sm[..., None] * 0.9)
        add_glow(img, sm, rim, 0.5, 2)
        add_glow(img, disk_mask(sx1, sy1, max(2, 0.045 * s)), (0.55, 1.0, 1.0), 2.8, 3)
        add_glow(img, disk_mask(sx1, sy1, max(1, 0.02 * s)), (1, 1, 1), 2.2, 1)

def crystal(img, cx, cy, size, color, glow=1.4):
    pts = [(cx, cy - size), (cx + size * 0.38, cy - size * 0.15),
           (cx + size * 0.2, cy + size * 0.8), (cx - size * 0.2, cy + size * 0.8),
           (cx - size * 0.38, cy - size * 0.15)]
    m = poly_mask(pts)
    img[:] = img * (1 - m[..., None] * 0.88) + np.asarray(color) * (m[..., None] * 0.88)
    facet = poly_mask([(cx, cy - size), (cx + size * 0.38, cy - size * 0.15), (cx + size * 0.05, cy + size * 0.2)])
    img[:] = img * (1 - facet[..., None] * 0.5) + np.asarray((1, 1, 1)) * (facet[..., None] * 0.5)
    add_glow(img, m, color, glow, 5)

def grid(img, horizon, color, alpha=0.5):
    m = np.zeros((H, W))
    for k in range(-14, 15):
        x = W / 2 + k * 46
        m += line_mask([(W / 2 + k * 7, horizon), (x, H)], 0, 80)
    for k in range(1, 12):
        y = horizon + (H - horizon) * (k / 11) ** 2
        m += line_mask([(0, y), (W, y)], 0, 140)
    m = np.clip(m, 0, 0.8)
    img[:] = img * (1 - m[..., None] * alpha) + np.asarray(color) * (m[..., None] * alpha)
    add_glow(img, m, color, 0.35, 3)

def save_ppm(img, path):
    a = np.clip(img, 0, 1)
    a = (a ** (1 / 1.05) * 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(f"P6\n{W} {H}\n255\n".encode())
        f.write(a.tobytes())

def shot(idx):
    rng = np.random.default_rng(400 + idx)
    if idx == 0:   # The Summoning
        img = vgrad((0.09, 0.03, 0.22), (0.62, 0.19, 0.40), 1.4)
        nebula(img, 11, (0.55, 0.18, 0.85), (0.95, 0.42, 0.30), 0.65)
        stars(img, 260, 12, (1, 0.95, 1), 1.0)
        planet(img, 392, 250, 118, (0.92, 0.72, 0.62), True, -0.38, 2.0)
        add_glow(img, disk_mask(392, 250, 160) * 0.25, (1, 0.55, 0.8), 0.5, 9)
        # chrome ridge
        add_poly(img, [(-20, 760), (120, 700), (250, 738), (380, 690), (560, 748), (560, 980), (-20, 980)], (0.10, 0.08, 0.20), 1.0, 0.0)
        add_poly(img, [(-20, 790), (120, 724), (250, 762), (380, 714), (560, 772), (560, 980), (-20, 980)], (0.03, 0.025, 0.09), 1.0, 0.0)
        add_glow(img, line_mask([(-20, 790), (120, 724), (250, 762), (380, 714), (560, 772)], 1, 200), (0.5, 0.9, 1.0), 0.9, 3)
        sigil(img, 250, 420, 78, (0.55, 0.95, 1.0), 0.2, 7, 0.55)
        traveller(img, 268, 760, 128, (0.35, 1.0, 0.95), True, True)
        add_glow(img, disk_mask(268, 760, 40) * 0.25, (0.3, 0.8, 1.0), 0.4, 6)
    elif idx == 1: # The Crystal
        img = vgrad((0.16, 0.03, 0.20), (0.03, 0.10, 0.20), 1.1)
        nebula(img, 21, (0.95, 0.35, 0.55), (0.25, 0.65, 0.95), 0.6)
        stars(img, 210, 22, (0.9, 1, 1), 0.9)
        for k, (cx, cy, sz, col) in enumerate([(300, 500, 190, (0.55, 1.0, 0.95)),
                                               (230, 640, 90, (0.95, 0.55, 1.0)),
                                               (372, 660, 70, (0.45, 0.85, 1.0))]):
            add_glow(img, disk_mask(cx, cy, sz * 1.2) * 0.18, col, 0.9, 10)
            crystal(img, cx, cy, sz, col, 1.6)
        traveller(img, 116, 800, 96, (0.95, 0.6, 1.0), True, True)
        add_glow(img, disk_mask(300, 500, 230) * 0.10, (1, 1, 1), 0.6, 14)
    elif idx == 2: # The Sigil Gate
        img = vgrad((0.02, 0.05, 0.16), (0.12, 0.02, 0.22), 1.6)
        nebula(img, 31, (0.35, 0.55, 1.0), (0.85, 0.25, 0.75), 0.7)
        stars(img, 320, 32, (1, 1, 1), 1.0)
        sigil(img, 270, 430, 168, (0.45, 1.0, 1.0), 0.1, 9, 0.95)
        sigil(img, 270, 430, 96, (1.0, 0.55, 0.95), -0.3, 6, 0.8)
        add_glow(img, disk_mask(270, 430, 190) * 0.12, (0.6, 0.9, 1.0), 0.8, 12)
        add_poly(img, [(-20, 820), (560, 806), (560, 980), (-20, 980)], (0.03, 0.03, 0.10), 1.0)
        add_glow(img, line_mask([(-20, 820), (560, 806)], 1, 200), (0.5, 1.0, 1.0), 0.7, 3)
        traveller(img, 270, 812, 92, (0.45, 1.0, 1.0), True, True)
    elif idx == 3: # Chrome Temple
        img = vgrad((0.03, 0.07, 0.18), (0.45, 0.12, 0.30), 1.3)
        nebula(img, 41, (0.25, 0.55, 0.95), (0.95, 0.45, 0.55), 0.55)
        stars(img, 230, 42, (0.95, 1, 1), 0.9)
        planet(img, 120, 230, 62, (0.85, 0.65, 0.9), False)
        # floating chrome temple
        add_poly(img, [(270, 330), (390, 470), (270, 520), (150, 470)], (0.55, 0.60, 0.78), 0.95, 0.7, (0.45, 0.9, 1.0))
        add_poly(img, [(270, 360), (355, 468), (270, 500), (185, 468)], (0.10, 0.12, 0.20), 0.9, 0.5, (0.5, 0.9, 1.0))
        add_poly(img, [(235, 470), (305, 470), (270, 330)], (0.75, 0.85, 1.0), 0.55, 0.8, (0.6, 1.0, 1.0))
        add_glow(img, line_mask([(270, 330), (270, 520)], 1, 100), (0.7, 1.0, 1.0), 1.0, 3)
        grid(img, 760, (0.45, 0.95, 1.0), 0.28)
        add_poly(img, [(-20, 792), (560, 792), (560, 980), (-20, 980)], (0.03, 0.035, 0.10), 1.0)
        traveller(img, 270, 792, 84, (0.5, 0.95, 1.0), True, True)
    elif idx == 4: # Twin Suns
        img = vgrad((0.10, 0.02, 0.18), (0.95, 0.40, 0.22), 1.8)
        nebula(img, 51, (0.95, 0.35, 0.45), (1.0, 0.7, 0.25), 0.5)
        stars(img, 150, 52, (1, 0.9, 0.8), 0.7, ymax=620)
        add_glow(img, disk_mask(200, 560, 92), (1.0, 0.45, 0.25), 1.2, 12)
        add_glow(img, disk_mask(345, 590, 60), (1.0, 0.8, 0.4), 1.1, 12)
        add_poly(img, [(-20, 720), (560, 700), (560, 980), (-20, 980)], (0.24, 0.06, 0.12), 1.0)
        add_glow(img, line_mask([(-20, 720), (560, 700)], 1, 200), (1.0, 0.75, 0.45), 1.0, 4)
        for k in range(9):
            add_glow(img, disk_mask(80 + k * 60, 860 + (k % 3) * 8, 3), (1.0, 0.6, 0.35), 0.7, 2)
        traveller(img, 270, 800, 116, (1.0, 0.65, 0.35), True, True)
        add_glow(img, poly_mask([(190, 806), (350, 806), (330, 980), (210, 980)]) * 0.30, (1.0, 0.5, 0.35), 0.5, 6)
    elif idx == 5: # Astral Serpent
        img = vgrad((0.02, 0.04, 0.14), (0.06, 0.18, 0.30), 1.2)
        nebula(img, 61, (0.25, 0.75, 0.85), (0.55, 0.25, 0.9), 0.6)
        stars(img, 300, 62, (0.9, 1, 1), 1.0)
        planet(img, 400, 300, 74, (0.55, 0.85, 0.85), True, 0.35, 1.8)
        # light serpent
        pts = []
        for k in range(60):
            a = k / 59 * 2.4 * math.pi
            rr = 120 + 26 * math.sin(a * 3)
            pts.append((270 + math.cos(a) * rr, 520 + math.sin(a) * rr * 0.62))
        sm = line_mask(pts, 2, 400)
        img[:] = img * (1 - sm[..., None] * 0.55) + np.asarray((0.35, 0.95, 1.0)) * (sm[..., None] * 0.55)
        add_glow(img, sm, (0.4, 1.0, 1.0), 1.7, 5)
        for k, p in enumerate(pts[::6]):
            add_glow(img, disk_mask(p[0], p[1], 4), (0.8, 1.0, 1.0), 1.2, 2)
        add_poly(img, [(-20, 840), (560, 840), (560, 980), (-20, 980)], (0.02, 0.05, 0.10), 1.0)
        traveller(img, 150, 848, 104, (0.4, 1.0, 1.0), True, True)
    elif idx == 6: # Crystal City
        img = vgrad((0.04, 0.02, 0.16), (0.40, 0.10, 0.32), 1.5)
        nebula(img, 71, (0.55, 0.35, 0.95), (0.95, 0.55, 0.35), 0.6)
        stars(img, 280, 72, (1, 0.95, 1), 1.0)
        planet(img, 110, 210, 54, (0.9, 0.7, 0.95), True, 0.2, 1.8)
        # crystal towers
        for k in range(9):
            cx = 40 + k * 60 + (k % 2) * 10
            h = 180 + (k * 47) % 170
            w = 26 + (k * 13) % 18
            col = (0.35 + 0.06 * k, 0.75, 0.95) if k % 2 else (0.85, 0.45, 0.95)
            add_poly(img, [(cx, 800 - h), (cx + w, 740), (cx + w * 0.7, 800), (cx - w * 0.7, 800), (cx - w, 740)], col, 0.9, 0.8, col)
            add_glow(img, line_mask([(cx, 800 - h), (cx, 800)], 0, 60), (1, 1, 1), 0.9, 2)
        grid(img, 800, (0.85, 0.5, 1.0), 0.35)
        traveller(img, 270, 872, 54, (0.9, 0.6, 1.0), True, True)
    else:          # The Return
        img = vgrad((0.02, 0.02, 0.12), (0.30, 0.06, 0.34), 1.4)
        nebula(img, 81, (0.55, 0.30, 1.0), (1.0, 0.45, 0.55), 0.75)
        stars(img, 380, 82, (1, 1, 1), 1.0)
        # galaxy swirl
        for arm in range(3):
            pts = []
            for k in range(70):
                a = k / 69 * 2.5 * math.pi + arm * 2 * math.pi / 3
                rr = 8 + k * 2.6
                pts.append((270 + math.cos(a) * rr, 380 + math.sin(a) * rr * 0.66))
            m = line_mask(pts, 3, 300)
            add_glow(img, m, (0.75, 0.75, 1.0) if arm != 1 else (1.0, 0.65, 0.9), 0.8, 6)
        add_glow(img, disk_mask(270, 380, 40), (1, 0.9, 1), 1.6, 8)
        sigil(img, 270, 470, 152, (1.0, 0.7, 0.95), 0.08, 8, 0.55)
        add_poly(img, [(-20, 830), (560, 830), (560, 980), (-20, 980)], (0.04, 0.02, 0.09), 1.0)
        add_glow(img, line_mask([(-20, 830), (560, 830)], 1, 200), (0.8, 0.5, 1.0), 0.8, 4)
        traveller(img, 270, 830, 170, (0.85, 0.6, 1.0), True, True)
        add_glow(img, disk_mask(270, 830, 70) * 0.18, (0.8, 0.45, 1.0), 0.6, 9)
    # lift the dark foreground so every still stays a finished frame
    horizons = [760, None, 812, 792, None, 840, 800, 830]
    tints = [(0.30, 0.20, 0.50), None, (0.16, 0.30, 0.48), (0.22, 0.28, 0.50),
             None, (0.12, 0.38, 0.42), (0.30, 0.14, 0.34), (0.34, 0.16, 0.42)]
    hz = horizons[idx]
    if hz is not None:
        yy2, xx2 = np.mgrid[0:H, 0:W]
        below = np.clip((yy2 - hz) / 3.0, 0, 1)
        depth = np.clip((yy2 - hz) / 210.0, 0, 1)
        tint = np.asarray(tints[idx]).reshape(1, 1, 3)
        img += tint * (below * (0.42 + 0.22 * np.exp(-depth * 3.2)))[..., None]
        img += below[..., None] * (0.05 * rng.random((H, W, 1)))
        for gx in (70, 170, 270, 370, 470):
            img += tint * (below * 0.02 * np.exp(-((xx2 - gx) / 22.0) ** 2))[..., None]
    # gentle scanline / airbrush finish
    yy = np.arange(H).reshape(H, 1, 1)
    img *= (1 - 0.035 * (yy % 3 == 0))
    img += 0.012 * rng.standard_normal((H, W, 3))
    return np.clip(img, 0, 1)

# ---------- soundtrack ----------
def soundtrack(path, dur=60.0, sr=44100):
    n = int(dur * sr)
    t = np.arange(n) / sr
    audio = np.zeros((n, 2))
    chords = [
        [73.42, 110.00, 185.00, 277.18, 329.63],
        [61.74, 92.50, 185.00, 220.00, 277.18],
        [49.00, 73.42, 123.47, 185.00, 246.94],
        [55.00, 82.41, 164.81, 277.18, 329.63],
    ]
    seg = dur / 8
    for k in range(8):
        ch = chords[k % 4]
        start = k * seg
        length = seg + 1.4
        m = int(length * sr)
        tt = np.arange(m) / sr
        env = np.minimum(1, tt / 1.2) * np.minimum(1, (length - tt) / 1.6)
        env = np.clip(env, 0, 1) ** 1.5
        left = np.zeros(m); right = np.zeros(m)
        for j, f in enumerate(ch):
            for det, pan in ((-0.0018, 0.25), (0.0018, 0.75)):
                w = (np.sin(2 * np.pi * (f + det * f) * tt) * 0.55 +
                     np.sin(2 * np.pi * (f * 2.002) * tt) * 0.12)
                w *= 1 + 0.15 * np.sin(2 * np.pi * 0.08 * tt + j)
                left += w * (1 - pan); right += w * pan
        # slow arpeggio sparkle
        for j in range(4):
            at = j * seg / 4 + 0.15
            freq = ch[(j + 2) % len(ch)] * 4
            if at < length:
                s0 = int(at * sr)
                ln = min(m - s0, int(2.2 * sr))
                if ln > 0:
                    tt2 = np.arange(ln) / sr
                    bell = np.sin(2 * np.pi * freq * tt2) * np.exp(-tt2 * 2.2) * 0.16
                    bell += np.sin(2 * np.pi * freq * 2.0 * tt2) * np.exp(-tt2 * 4) * 0.05
                    left[s0:s0 + ln] += bell * 0.8; right[s0:s0 + ln] += bell
        i0 = int(start * sr); i1 = min(n, i0 + m)
        audio[i0:i1, 0] += (left * env)[:i1 - i0] * 0.12
        audio[i0:i1, 1] += (right * env)[:i1 - i0] * 0.12
    # sub pulse
    for k in range(16):
        s0 = int(k * dur / 16 * sr); ln = int(1.6 * sr)
        tt = np.arange(min(ln, n - s0)) / sr
        bass = np.sin(2 * np.pi * chords[(k // 2) % 4][0] * tt) * np.exp(-tt * 1.4) * 0.20
        audio[s0:s0 + len(tt), 0] += bass; audio[s0:s0 + len(tt), 1] += bass
    # whoosh at each cut
    rng = np.random.default_rng(9)
    for k in range(1, 8):
        c = int(k * seg * sr); ln = int(0.9 * sr)
        noise = rng.standard_normal((ln, 2))
        noise = np.cumsum(noise, axis=0); noise -= np.mean(noise, axis=0)
        noise /= (np.max(np.abs(noise)) + 1e-9)
        env = np.hanning(ln)[:, None] ** 2
        audio[c - ln // 2:c + ln // 2] += noise * env * 0.10
    # airy shimmer
    sh = rng.standard_normal((n, 2))
    for _ in range(4):
        sh = (sh + np.roll(sh, 1, 0)) / 2
    audio += sh * 0.012
    # echoes / space
    out = audio.copy()
    for delay, gain in ((0.23, 0.28), (0.37, 0.18), (0.61, 0.10)):
        d = int(delay * sr)
        out[d:] += audio[:-d] * gain
    out = np.tanh(out * 1.5) * 0.92
    out = np.clip(out, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((out * 32767).astype(np.int16).tobytes())

# ---------- build ----------
def main():
    assemble_only = "--assemble" in sys.argv
    print("rendering 8 shots ...")
    for i in range(8 if not assemble_only else 0):
        img = shot(i)
        ppm = os.path.join(OUT, f"shot{i}.ppm")
        save_ppm(img, ppm)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", ppm,
                        "-vf", "scale=1080:1920:flags=lanczos", "-frames:v", "1",
                        os.path.join(OUT, f"shot{i}.png")], check=True)
        print("  shot", i + 1)
    print("synthesising soundtrack ...")
    if not assemble_only:
        soundtrack(os.path.join(OUT, "soundtrack.wav"))
    print("encoding 8 clips ...")
    for i in range(8):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", os.path.join(OUT, f"shot{i}.png"),
                        "-vf", "zoompan=z='min(zoom+0.00035,1.075)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=180:s=1080x1920:fps=24",
                        "-frames:v", "180", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-pix_fmt", "yuv420p", os.path.join(OUT, f"clip{i}.mp4")], check=True)
    with open(os.path.join(OUT, "list.txt"), "w") as f:
        for i in range(8):
            f.write(f"file '{OUT}/clip{i}.mp4'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", os.path.join(OUT, "list.txt"), "-c", "copy", os.path.join(OUT, "silent.mp4")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(OUT, "silent.mp4"),
                    "-i", os.path.join(OUT, "soundtrack.wav"), "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                    os.path.join(OUT, "video.mp4")], check=True)
    print("wrote", os.path.join(OUT, "video.mp4"))

if __name__ == "__main__":
    main()
