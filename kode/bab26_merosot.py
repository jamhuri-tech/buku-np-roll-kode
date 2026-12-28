import numpy as np
import matplotlib.pyplot as plt

def matriks_1d(N, h):
    """Turunan kedua grid sel, data Dirichlet nol di kedua ujung."""
    I = np.eye(N)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    T[0, -1] = T[-1, 0] = 0.0
    T[0, 0] = T[-1, -1] = -3.0
    return T / h**2

def lap(u, h, tepi):
    """Laplacian 5 titik; tepi = (x-, x+, y-, y+) data Dirichlet."""
    d = np.zeros_like(u)
    for a in range(2):
        um, up = np.roll(u, 1, axis=a), np.roll(u, -1, axis=a)
        w = np.moveaxis(u, a, 0)
        np.moveaxis(um, a, 0)[0] = 2 * tepi[2 * a] - w[0]
        np.moveaxis(up, a, 0)[-1] = 2 * tepi[2 * a + 1] - w[-1]
        d += (um - 2 * u + up) / h**2
    return d

class Masalah:
    """u_t = lap u + s dengan s diskret, sehingga um solusi PDB-nya."""
    def __init__(self, N, um, umt):
        self.h, self.um, self.umt = 1 / N, um, umt
        self.x = (np.arange(N) + 0.5) / N
        self.X, self.Y = np.meshgrid(self.x, self.x, indexing="ij")
        self.lam, self.V = np.linalg.eigh(matriks_1d(N, self.h))

    def u(self, t):
        return self.um(self.X, self.Y, t)

    def data(self, t):
        """Seluruh bagian yang tidak memuat u: s(t) dan data batas."""
        x, um, nol = self.x, self.um, np.zeros_like(self.X)
        tepi = (um(0, x, t), um(1, x, t), um(x, 0, t), um(x, 1, t))
        s = self.umt(self.X, self.Y, t) - lap(self.u(t), self.h, tepi)
        return s + lap(nol, self.h, tepi)

    def A(self, u):
        return lap(u, self.h, (0, 0, 0, 0))

    def balik(self, r, c):
        """Selesaikan (I - c A) w = r dengan pemisahan mode."""
        w = self.V.T @ r @ self.V
        w /= 1 - c * (self.lam[:, None] + self.lam)
        return self.V @ w @ self.V.T

def dirk(p, dt, n, a, c):
    """DIRK dengan baris terakhir a sebagai bobot (kaku-akurat)."""
    u = p.u(0)
    for i in range(n):
        k = []
        for baris, ci in zip(a, c):
            y = u + dt * sum((q * kk for q, kk in zip(baris, k)), 0 * u)
            r = p.A(y) + p.data((i + ci) * dt)
            aii = baris[len(k)]
            k.append(p.balik(r, dt * aii) if aii else r)
        u = u + dt * sum(q * kk for q, kk in zip(a[-1], k))
    return u

def bdf3(p, dt, n):
    """BDF3 langkah tetap; tiga nilai awal dari solusi eksak."""
    u = [p.u(0), p.u(dt), p.u(2 * dt)]
    for i in range(3, n + 1):
        r = (18 * u[2] - 9 * u[1] + 2 * u[0]
             + 6 * dt * p.data(i * dt)) / 11
        u = [u[1], u[2], p.balik(r, 6 * dt / 11)]
    return u[2]

g2 = 1 - np.sqrt(0.5)
g3 = 0.4358665215084590
b1 = -(6 * g3**2 - 16 * g3 + 1) / 4
b2 = (6 * g3**2 - 20 * g3 + 5) / 4
metode = {
    "Crank-Nicolson": lambda p, dt, n: dirk(
        p, dt, n, [[0.0], [0.5, 0.5]], (0, 1)),
    "SDIRK2": lambda p, dt, n: dirk(
        p, dt, n, [[g2], [1 - g2, g2]], (g2, 1)),
    "SDIRK3": lambda p, dt, n: dirk(
        p, dt, n, [[g3], [(1 - g3) / 2, g3], [b1, b2, g3]],
        (g3, (1 + g3) / 2, 1)),
    "BDF3": bdf3}

# Dua solusi pilihan: tepi nol, dan tepi yang berubah terhadap waktu
c, s, w = np.cos, np.sin, 3.0
kasus = {
    "tepi nol": (
        lambda x, y, t: s(np.pi * x) * s(np.pi * y) * c(w * t),
        lambda x, y, t: -w * s(np.pi * x) * s(np.pi * y) * s(w * t)),
    "tepi berubah": (
        lambda x, y, t: c(x + 2 * y) * c(w * t),
        lambda x, y, t: -w * c(x + 2 * y) * s(w * t))}

langkah, hasil = (10, 20, 40, 80, 160), {}
for nama, (um, umt) in kasus.items():
    p = Masalah(64, um, umt)
    print(f"{nama}, N = 64; langkah", *langkah)
    for m, jalan in metode.items():
        e = np.array([np.abs(jalan(p, 1 / n, n) - p.u(1)).max()
                      for n in langkah])
        hasil[nama, m] = e
        print(f"{m:15s}" + " ".join(f"{q:.1e}" for q in e)
              + " orde " + " ".join(f"{q:4.2f}" for q in
                                     np.log2(e[:-1] / e[1:])))

print("SDIRK3, tepi berubah, orde 80 ke 160 langkah; maks dan rms")
for N in (4, 8, 16, 32):
    p = Masalah(N, *kasus["tepi berubah"])
    d = [metode["SDIRK3"](p, 1 / n, n) - p.u(1) for n in (80, 160)]
    m, q = [np.log2(n(d[0]) / n(d[1])) for n in
            (lambda e: np.abs(e).max(), lambda e: np.sqrt(np.mean(e**2)))]
    print(f"  N = {N:3d}   {m:.2f}   {q:.2f}")

# Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.3),
                       width_ratios=(1, 1, 0.95))
dt = 1 / np.array(langkah)
for a, nama in zip(ax, kasus):
    for m, gaya in zip(metode, ("^-", "v-", "o-", "s-")):
        a.loglog(dt, hasil[nama, m], gaya, ms=3, label=m)
    a.set(title=nama, xlabel=r"$\Delta t$", ylim=(3e-8, 6e-3))
ax[0].set_ylabel("galat maksimum")
ax[1].set_yticklabels([])
fig.legend(*ax[0].get_legend_handles_labels(), ncols=4,
           loc="outside upper center")
p = Masalah(64, *kasus["tepi berubah"])
d = metode["SDIRK3"](p, 1 / 40, 40) - p.u(1)
im = ax[2].pcolormesh(p.X, p.Y, np.abs(d), rasterized=True)
fig.colorbar(im, ax=ax[2], orientation="horizontal", aspect=14)
ax[2].set(title="galat SDIRK3", aspect="equal", xticks=[0, 1],
          yticks=[0, 1])
fig.savefig("../gambar/bab26_merosot.pdf")
