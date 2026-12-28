import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def primitif(w, g):
    """[rho, m, e] menjadi [rho, u, p]."""
    r, m, e = w
    return np.array([r, m / r, (g - 1) * (e - 0.5 * m**2 / r)])

def kekal(z, g):
    """[rho, u, p] menjadi [rho, m, e]."""
    r, u, p = z
    return np.array([r, r * u, p / (g - 1) + 0.5 * r * u**2])

def flux(z, g):
    r, u, p = z
    e = kekal(z, g)[2]
    return np.array([r * u, r * u**2 + p, (e + p) * u])

def rusanov(zl, zr, g):
    c = [np.abs(z[1]) + np.sqrt(g * z[2] / z[0]) for z in (zl, zr)]
    return (0.5 * (flux(zl, g) + flux(zr, g))
            - 0.5 * np.maximum(*c) * (kekal(zr, g)
                                       - kekal(zl, g)))

def hllc(zl, zr, g):
    """Tiga gelombang: kiri sl, kontak s, kanan sr."""
    (rl, ul, pl), (rr, ur, pr) = zl, zr
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    sl = np.minimum(ul - cl, ur - cr)
    sr = np.maximum(ul + cl, ur + cr)
    s = ((pr - pl + rl * ul * (sl - ul) - rr * ur * (sr - ur))
         / (rl * (sl - ul) - rr * (sr - ur)))

    def bintang(z, sk):
        r, u, p = z
        w = kekal(z, g)
        rs = r * (sk - u) / (sk - s)
        es = w[2] / r + (s - u) * (s + p / (r * (sk - u)))
        return flux(z, g) + sk * (np.array([rs, rs * s, rs * es]) - w)

    return np.where(sl >= 0, flux(zl, g), np.where(
        s >= 0, bintang(zl, sl), np.where(
            sr > 0, bintang(zr, sr), flux(zr, g))))

def minmod(a, b):
    """Limiter minmod: kemiringan terkecil jika tandanya sama."""
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a),
                                                        np.abs(b))

def laju(w, dx, g, riemann, lewat_primitif):
    """-dq/dx dengan MUSCL; kedua ujung transmissive."""
    v = primitif(w, g) if lewat_primitif else w
    vm, vp = np.roll(v, 1, axis=1), np.roll(v, -1, axis=1)
    vm[:, 0], vp[:, -1] = v[:, 0], v[:, -1]
    s = minmod(v - vm, vp - v)
    ki, ka = v + 0.5 * s, np.roll(v - 0.5 * s, -1, axis=1)
    ka[:, -1] = v[:, -1]
    if not lewat_primitif:
        ki, ka = primitif(ki, g), primitif(ka, g)
    q = riemann(ki, ka, g)             # q[:, j] = q_{j+1/2}
    qm = np.roll(q, 1, axis=1)
    qm[:, 0] = flux(primitif(w[:, :1], g), g)[:, 0]
    return -(q - qm) / dx

def sentral(t, y, dx, g):
    """Beda sentral biasa, tanpa limiter dan tanpa difusi numerik."""
    w = y.reshape(3, -1)
    q = flux(primitif(w, g), g)
    qp, qm = np.roll(q, -1, axis=1), np.roll(q, 1, axis=1)
    qp[:, -1], qm[:, 0] = q[:, -1], q[:, 0]
    return (-(qp - qm) / (2 * dx)).ravel()

def eksak(x, t, zl, zr, g):
    """Solusi eksak masalah Riemann untuk persamaan Euler."""
    def fk(p, z):
        r, u, pk = z
        c = np.sqrt(g * pk / r)
        if p > pk:
            return (p - pk) * np.sqrt(2 / r / ((g + 1) * p
                                               + (g - 1) * pk))
        return 2 * c / (g - 1) * ((p / pk)**((g - 1) / (2 * g)) - 1)
    du = zr[1] - zl[1]
    ps = brentq(lambda p: fk(p, zl) + fk(p, zr) + du, 1e-9,
                100 * max(zl[2], zr[2]), xtol=1e-14, rtol=1e-14)
    us = 0.5 * (zl[1] + zr[1] + fk(ps, zr) - fk(ps, zl))
    s = np.asarray(x) / t
    hasil = np.empty((3, s.size))
    for z, k in ((zl, -1), (zr, 1)):
        r, u, p = z
        c, a = np.sqrt(g * p / r), k * s         # a: arah ke luar
        if ps > p:                     # kejut
            n = (g + 1) / (2 * g) * ps / p + (g - 1) / (2 * g)
            muka = k * u + c * np.sqrt(n)
            b = (g - 1) / (g + 1)
            rs = r * (ps / p + b) / (b * ps / p + 1)
            w = np.where(a > muka, np.array(z)[:, None],
                         np.array([rs, us, ps])[:, None])
        else:                          # kipas
            rs = r * (ps / p)**(1 / g)
            cs = np.sqrt(g * ps / rs)
            cf = (2 * c + (g - 1) * (a - k * u)) / (g + 1)
            kipas = np.array([
                r * np.clip(cf / c, 1e-9, None)**(2 / (g - 1)),
                k * (a - cf),
                p * np.clip(cf / c, 1e-9, None)**(2 * g / (g - 1))])
            w = np.where(a > k * u + c, np.array(z)[:, None],
                         np.where(a < k * us + cs,
                                  np.array([rs, us, ps])[:, None], kipas))
        sisi = k * (s - us) >= 0
        hasil[:, sisi] = w[:, sisi]
    return hasil, ps, us

def jalankan(N, zl, zr, t_akhir, g, riemann=hllc,
             lewat_primitif=True):
    """SSP-RK3 dengan bilangan Courant 0.4; berhenti bila p <= 0."""
    dx = 1 / N
    x = (np.arange(N) + 0.5) * dx - 0.5
    w = kekal(np.where(x < 0, np.array(zl)[:, None],
                       np.array(zr)[:, None]), g)
    t = 0.0
    while t < t_akhir:
        r, u, p = primitif(w, g)
        if not (np.all(p > 0) and np.all(r > 0)):
            return x, None, t
        dt = min(0.4 * dx / np.max(np.abs(u) + np.sqrt(g * p / r)),
                 t_akhir - t)
        with np.errstate(all="ignore"):
            k = lambda q: q + dt * laju(q, dx, g, riemann,
                                      lewat_primitif)
            w1 = k(w)
            w2 = 0.75 * w + 0.25 * k(w1)
            w = w / 3 + 2 / 3 * k(w2)
        t += dt
    return x, primitif(w, g), t

g = 1.4                                # nisbah kalor jenis udara
kasus = {
    "Sod": ((1, 0, 1), (0.125, 0, 0.1), 0.2),
    "ledakan": ((1, 0, 1000), (1, 0, 0.01), 0.012),
    "hampir hampa": ((1, -2, 0.4), (1, 2, 0.4), 0.15)}

# 1. Beda sentral dengan solve_ivp pada tabung kejut Sod
zl, zr, ta = kasus["Sod"]
x = (np.arange(200) + 0.5) / 200 - 0.5
w0 = kekal(np.where(x < 0, np.array(zl)[:, None],
                    np.array(zr)[:, None]), g)

def habis(t, y, dx, g):
    """Nol ketika tekanan terkecil mencapai nol."""
    return primitif(y.reshape(3, -1), g)[2].min()

habis.terminal = True
sol = solve_ivp(sentral, (0, ta), w0.ravel(), args=(1 / 200, g),
                rtol=1e-6, atol=1e-8, events=habis)
print(f"beda sentral, Sod, N = 200: p = 0 pada t = {sol.t[-1]:.4f}")

# 2. Empat susunan pada tiga masalah
susunan = [("Rusanov, kekal", rusanov, False),
           ("Rusanov, primitif", rusanov, True),
           ("HLLC, kekal", hllc, False), ("HLLC, primitif", hllc, True)]
print("galat L1 rapat massa, N = 200")
for nama, (zl, zr, ta) in kasus.items():
    print(f"  {nama}: p* = {eksak([0.0], ta, zl, zr, g)[1]:.5g}, "
          f"u* = {eksak([0.0], ta, zl, zr, g)[2]:.5g}")
    for s, r, pr in susunan:
        x, z, t = jalankan(200, zl, zr, ta, g, r, pr)
        if z is None:
            print(f"    {s:18s} p <= 0 pada t = {t:.2e}")
        else:
            e = np.abs(z[0] - eksak(x, ta, zl, zr, g)[0][0]).mean()
            print(f"    {s:18s} {e:.4f}")

# 3. Konvergensi HLLC-primitif, dan puncak rapat massa ledakan
print("HLLC, primitif: galat L1 rapat massa dan orde")
print("    N    Sod          ledakan      puncak   hampir hampa")
lama = np.full(3, np.nan)
zl, zr, ta = kasus["ledakan"]
puncak = eksak(np.linspace(-0.5, 0.5, 20001), ta, zl, zr, g)[0][0].max()
simpan = {}
for N in (100, 200, 400, 800):
    e = np.empty(3)
    for i, (nama, (zl, zr, ta)) in enumerate(kasus.items()):
        x, z, _ = jalankan(N, zl, zr, ta, g)
        simpan[nama, N] = x, z
        e[i] = np.abs(z[0] - eksak(x, ta, zl, zr, g)[0][0]).mean()
    o = np.log2(lama / e)
    print(f"{N:5d}  {e[0]:.4f} {o[0]:4.2f}  {e[1]:.4f} {o[1]:4.2f}   "
          f"{simpan['ledakan', N][1][0].max():6.3f}   "
          f"{e[2]:.4f} {o[2]:4.2f}")
    lama = e
print(f"puncak eksak {puncak:.3f}")

# Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.0))
xh = np.linspace(-0.5, 0.5, 4001)
for a, (nama, (zl, zr, ta)) in zip(ax, kasus.items()):
    a.plot(xh, eksak(xh, ta, zl, zr, g)[0][0], "k", lw=0.7, label="eksak")
    x, z = simpan[nama, 200]
    a.plot(x, z[0], "C3o", ms=1.4, mew=0, label="$N=200$")
    a.set(title=nama, xlabel="$x$")
ax[0].set_ylabel(r"$\rho$")
ax[1].set_xlim(0, 0.45)
ax[0].legend()
fig.savefig("../gambar/bab27_euler.pdf")
