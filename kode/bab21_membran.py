import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.special import jn_zeros, jv
import matplotlib.pyplot as plt

def hantu(u, sisi, dr):
    """Ghost point grid sel di luar tepi lingkaran.

    sisi: ("D", g) nilai u; ("N", p) turunan ke arah luar domain;
    ("R", (beta, u_inf)) dengan -u_n = beta (u - u_inf). Data berupa
    bilangan atau array sepanjang theta.
    """
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + dr * data
    b, u_inf = data[0] * dr, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def lap_polar(u, r, dr, bc):
    """Laplacian polar 5 titik; bc = (dalam, luar), dalam None: pusat."""
    um = np.roll(u, 1, axis=0)
    up = np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r, dt = r[:, None], 2 * np.pi / u.shape[1]
    radial = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r
    sudut = np.roll(u, 1, axis=1) - 2 * u + np.roll(u, -1, axis=1)
    return radial / dr**2 + sudut / (r * dt)**2

def grid_polar(N, Nt, a=0.0, b=1.0):
    """r_i = a + (i + 1/2) dr di a < r < b dan theta_k = k dt."""
    dr = (b - a) / N
    r = a + (np.arange(N) + 0.5) * dr
    return r, dr, np.arange(Nt) * 2 * np.pi / Nt

def saring(u, lebih=1):
    """Buang mode sudut m > i + lebih di lingkaran ke-i."""
    c = np.fft.rfft(u, axis=1)
    i, m = np.indices(c.shape)
    c[m > i + lebih] = 0.0
    return np.fft.irfft(c, u.shape[1], axis=1)

def f(t, y, shape, r, dr, bc, c, filter):
    """u_t = v, v_t = c^2 lap u; y = [u, v]."""
    u, v = y.reshape(2, *shape)
    d = lap_polar(u, r, dr, bc)
    return np.concatenate([v.ravel(),
                           c**2 * (saring(d) if filter else d).ravel()])

def energi(u, v, r, dr, c):
    """Energi diskret membran dengan u = 0 di r = r_luar."""
    dt = 2 * np.pi / u.shape[1]
    q = (np.roll(u, -1, axis=0) - u)[:-1] / dr
    p = (np.roll(u, -1, axis=1) - u) / (r[:, None] * dt)
    sisi = (r[:-1] + dr / 2)[:, None]
    tepi = (r[-1] + dr / 2) * np.sum((2 * u[-1] / dr)**2) / 2
    return dr * dt * (0.5 * np.sum(r[:, None] * (v**2 + c**2 * p**2))
                      + 0.5 * c**2 * (np.sum(sisi * q**2) + tepi))

def omega_h(m, n, r, dr, Nt, c):
    """Frekuensi mode (m, n) dari matriks radial dengan u(1) = 0."""
    k2 = (Nt / np.pi * np.sin(m * np.pi / Nt))**2
    d = -2 / dr**2 - k2 / r**2
    d[-1] -= (r[-1] + dr / 2) / r[-1] / dr**2
    e = (r[:-1] + dr / 2) / np.sqrt(r[:-1] * r[1:]) / dr**2
    return c * np.sqrt(-eigh_tridiagonal(d, e)[0][-n])

# 1) Satu mode: galat, frekuensi, energi, dan nfev
c, bc, t_akhir = 1.0, (None, ("D", 0.0)), 1.5
opsi = dict(method="DOP853", rtol=1e-8, atol=1e-10)
print("mode (m, n), t = 1.5, dengan saringan")
print("  mode    N    galat     orde  omega_h    omega      "
      "energi    nfev")
for m, n in ((0, 1), (1, 1), (2, 1), (1, 2)):
    al, lama = jn_zeros(m, n)[-1], None
    for N in (16, 32, 64):
        r, dr, th = grid_polar(N, 2 * N)
        p = jv(m, al * r)[:, None] * np.cos(m * th)
        p0 = saring(p)
        sol = solve_ivp(f, (0, t_akhir), np.r_[p0.ravel(),
                                               0 * p0.ravel()],
                        t_eval=[t_akhir],
                        args=(p.shape, r, dr, bc, c, True), **opsi)
        u, v = sol.y[:, 0].reshape(2, *p.shape)
        e = np.abs(u - p * np.cos(al * c * t_akhir)).max()
        de = energi(u, v, r, dr, c) / energi(p0, 0 * p, r, dr, c) - 1
        orde = f"{np.log2(lama / e):.2f}" if lama else "  - "
        lama = e
        print(f"  ({m},{n})  {N:3d}   {e:.2e}   {orde}  "
              f"{omega_h(m, n, r, dr, 2 * N, c):8.5f}  {al * c:8.5f}  "
              f"{abs(de):.0e}  {sol.nfev:6d}")
N = 64
r, dr, th = grid_polar(N, 2 * N)
p = jv(1, jn_zeros(1, 1)[0] * r)[:, None] * np.cos(th)
sol = solve_ivp(f, (0, t_akhir), np.r_[p.ravel(), 0 * p.ravel()],
                t_eval=[t_akhir],
                args=(p.shape, r, dr, bc, c, False), **opsi)
print(f"  (1,1) N = 64 tanpa saringan: nfev {sol.nfev}")

# 2) Membran dipukul di (0.6, 0): spektrum di titik lain
N, t_rekam, n_t = 32, 40.0, 2048
r, dr, th = grid_polar(N, 2 * N)
X, Y = r[:, None] * np.cos(th), r[:, None] * np.sin(th)
v0 = saring(np.exp(-((X - 0.6)**2 + Y**2) / (2 * 0.1**2)))
tt = np.arange(n_t) * t_rekam / n_t
sol = solve_ivp(f, (0, t_rekam), np.r_[0 * v0.ravel(), v0.ravel()],
                t_eval=tt, method="DOP853", rtol=1e-6, atol=1e-8,
                args=(X.shape, r, dr, bc, c, True))
i, k = int(0.7 * N), 3                            # theta = 17 derajat
sinyal = sol.y[i * 2 * N + k]
spektrum = np.abs(np.fft.rfft(sinyal * np.hanning(n_t), 8 * n_t))
w_fft = 2 * np.pi * np.fft.rfftfreq(8 * n_t, t_rekam / n_t)
print("membran dipukul, N = 32: puncak spektrum")
print("  mode    omega_h   puncak   omega_mn/omega_01   omega_mn/"
      "omega_11")
for m, n in ((0, 1), (1, 1), (2, 1), (0, 2), (3, 1), (1, 2)):
    wh = omega_h(m, n, r, dr, 2 * N, c)
    dekat = np.abs(w_fft - wh) < 0.1
    puncak = w_fft[dekat][np.argmax(spektrum[dekat])]
    al = jn_zeros(m, n)[-1]
    print(f"  ({m},{n})  {wh:8.4f}  {puncak:8.4f}      "
          f"{al / jn_zeros(0, 1)[0]:.4f}              "
          f"{al / jn_zeros(1, 1)[0]:.4f}")

fig = plt.figure(figsize=(4.843, 3.9))
atas, tengah, bawah = fig.subfigures(3, 1, height_ratios=[1, 1, 1.15])
r1, _, _ = grid_polar(60, 1)
t1 = np.linspace(0, 2 * np.pi, 121)
xx, yy = r1[:, None] * np.cos(t1), r1[:, None] * np.sin(t1)
mode = ((0, 1), (1, 1), (2, 1), (0, 2), (3, 1), (1, 2))
for ax, (m, n) in zip(atas.subplots(1, 6), mode):
    p = jv(m, jn_zeros(m, n)[-1] * r1)[:, None] * np.cos(m * t1)
    b = np.abs(p).max()
    ax.pcolormesh(xx, yy, p, cmap="RdBu_r", vmin=-b, vmax=b,
                  shading="gouraud", rasterized=True)
    if (m, n) != (0, 1):
        ax.contour(xx, yy, p, [0.0], colors="k", linewidths=0.7)
    ax.set(aspect="equal", title=f"$({m},{n})$")
    ax.axis("off")
tutup = np.append(th, 2 * np.pi)
xx, yy = r[:, None] * np.cos(tutup), r[:, None] * np.sin(tutup)
for ax, t in zip(tengah.subplots(1, 6), (0.1, 0.4, 0.8, 1.2, 1.6, 2.0)):
    u = sol.y[:X.size, np.argmin(np.abs(tt - t))].reshape(X.shape)
    b = np.abs(u).max()
    ax.pcolormesh(xx, yy, np.c_[u, u[:, 0]], cmap="RdBu_r", vmin=-b,
                  vmax=b, shading="gouraud", rasterized=True)
    ax.plot(np.cos(t1), np.sin(t1), "k-", lw=0.4)
    ax.set(aspect="equal", title=f"$t={t}$")
    ax.axis("off")
ax = bawah.subplots()
ax.semilogy(w_fft, spektrum / spektrum.max(), "k-", lw=0.7)
for m, n in mode:
    wh = omega_h(m, n, r, dr, 2 * N, c)
    ax.axvline(wh, color="C3", lw=0.5, ls="--")
    ax.text(wh, 1.8, f"$({m},{n})$", ha="center", va="bottom")
ax.set(xlim=(1.5, 7.5), ylim=(1e-5, 1.5), xlabel=r"$\omega$",
       ylabel="spektrum")
fig.savefig("../gambar/bab21_membran.pdf")
