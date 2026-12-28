import numpy as np
from scipy.special import erfc
import matplotlib.pyplot as plt

def hantu(u, sisi, h):
    """Ghost point grid sel di luar satu tepi.

    sisi: ("D", g) nilai u; ("N", p) turunan ke arah luar domain;
    ("R", (beta, u_inf)) dengan -u_n = beta (u - u_inf). Data berupa
    bilangan atau array sepanjang tepi.
    """
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + h * data
    b, u_inf = data[0] * h, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def lap3(u, h, bc):
    """Laplacian 7 titik; bc = (x-, x+, y-, y+, z-, z+).

    None: entri np.roll dibiarkan (periodik). Data batas: bilangan
    atau array 2D seukuran sisinya.
    """
    d = np.zeros_like(u)
    for axis in range(3):
        um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
        w = np.moveaxis(u, axis, 0)
        if bc[2 * axis] is not None:
            np.moveaxis(um, axis, 0)[0] = hantu(
                w[0], bc[2 * axis], h[axis])
        if bc[2 * axis + 1] is not None:
            np.moveaxis(up, axis, 0)[-1] = hantu(
                w[-1], bc[2 * axis + 1], h[axis])
        d += (um - 2 * u + up) / h[axis]**2
    return d

def nolkan(bc):
    """bc yang sama dengan semua data batas nol."""
    return tuple(None if s is None else
                 (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0)
                 for s in bc)

def matriks_1d(N, h, kiri, kanan):
    """Matriks turunan kedua satu sumbu, data batas nol (N >= 3)."""
    I = np.eye(N)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, kiri), (-1, 0, kanan)):
        if sisi is not None:
            T[tepi, lawan] = 0.0
            T[tepi, tepi] += hantu(1.0, sisi, h)
    return T / h**2

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def kali(V, u, axis):
    """Kalikan matriks V dengan array u sepanjang satu sumbu."""
    return np.moveaxis(np.tensordot(V, u, axes=(1, axis)), 0, axis)

def mode_3d(shape, h, bc):
    """Nilai eigen lap3 (array 3D) dan vektor eigen tiap sumbu."""
    bc = nolkan(bc)
    lam, V = zip(*[np.linalg.eigh(matriks_1d(shape[a], h[a],
                                             *bc[2 * a:2 * a + 2]))
                   for a in range(3)])
    return lam[0][:, None, None] + lam[1][:, None] + lam[2], V

def terapkan(g, u, V):
    """g(A) u, dengan g array nilai fungsi pada nilai eigen."""
    for a in range(3):
        u = kali(V[a].T, u, a)
    u = g * u
    for a in range(3):
        u = kali(V[a], u, a)
    return u

def green(sumbu, x0, L, tau, n=16, m=1, diri=False):
    """Potensial eksak muatan satuan di x0, u = 0 di sisi balok.

    Bagian dekat: bayangan dengan erfc; bagian jauh: deret sinus.
    diri=True membuang 1/(4 pi r) milik muatan itu sendiri.
    """
    k = [np.arange(1, n + 1) * np.pi / l for l in L]
    X = [np.sin(np.outer(x, q)) for x, q in zip(sumbu, k)]
    c = [np.sin(q * s) for q, s in zip(k, x0)]
    k2 = (k[0]**2)[:, None, None] + (k[1]**2)[:, None] + k[2]**2
    u = 8 / np.prod(L) * np.exp(-k2 * tau) / k2
    u = u * c[0][:, None, None] * c[1][:, None] * c[2]
    for a in range(3):
        u = kali(X[a], u, a)
    letak = [[(s * q + 2 * j * l, s) for j in range(-m, m + 1)
              for s in (1, -1)] for q, l in zip(x0, L)]
    for a, sa in letak[0]:
        for b, sb in letak[1]:
            for c, sc in letak[2]:
                r = np.sqrt((sumbu[0] - a)[:, None, None]**2
                            + (sumbu[1] - b)[:, None]**2
                            + (sumbu[2] - c)**2)
                if diri and (a, b, c) == tuple(x0):
                    u -= 1 / (4 * np.pi * np.sqrt(np.pi * tau))
                    continue
                r = np.maximum(r, 1e-9)       # titik di muatan
                u += sa * sb * sc * erfc(r / np.sqrt(4 * tau)) \
                    / (4 * np.pi * r)
    return u

def sebar(q, x0, n, h):
    """Muatan q dibagi trilinear ke delapan sel, dibagi volume sel."""
    s = np.zeros(n)
    i = [int(np.floor(x0[a] / h[a] - 0.5)) for a in range(3)]
    al = [x0[a] / h[a] - 0.5 - i[a] for a in range(3)]
    w = [np.array([1 - v, v]) for v in al]
    s[i[0]:i[0]+2, i[1]:i[1]+2, i[2]:i[2]+2] = q / np.prod(h) \
        * w[0][:, None, None] * w[1][:, None] * w[2]
    return s

def terdekat(q, x0, n, h):
    """Muatan q utuh di sel yang memuat x0."""
    s = np.zeros(n)
    s[tuple(int(x0[a] / h[a]) for a in range(3))] = q / np.prod(h)
    return s

def jarak(sumbu, x0):
    """Jarak setiap titik ke x0."""
    return np.sqrt((sumbu[0] - x0[0])[:, None, None]**2
                   + (sumbu[1] - x0[1])[:, None]**2
                   + (sumbu[2] - x0[2])**2)

L, bc = (1.0, 4 / 3, 2 / 3), (("D", 0.0),) * 6

def siapkan(N):
    """Grid h = 1/N di balok 1 x 4/3 x 2/3 dan modenya."""
    n = (N, 4 * N // 3, 2 * N // 3)
    sumbu, h = zip(*[grid_sel(n[a], 0, L[a]) for a in range(3)])
    return n, sumbu, h, *mode_3d(n, h, bc)

# 0) Rumus eksak tidak boleh bergantung pada tau
x0 = (2.5 / 9, 4.5 / 9, 2.5 / 9)
n, sumbu, h, lam, V = siapkan(12)
beda = green(sumbu, x0, L, 0.02) - green(sumbu, x0, L, 0.03)
print(f"green: selisih dua nilai tau {np.abs(beda).max():.0e}")
pusat = [np.array([q]) for q in x0]
w0 = green(pusat, x0, L, 0.02, diri=True)[0, 0, 0]
print(f"bagian teratur di muatan w(x0) = {w0:.6f}")

# 1) Muatan di pusat sel: N dikalikan 3 supaya letaknya tetap
print("  N    galat r>0.2   orde   u di muatan   h (u - w)   r_e / h"
      "   flux keluar")
lama = None
for N in (9, 27, 81):
    n, sumbu, h, lam, V = siapkan(N)
    u = terapkan(-1 / lam, terdekat(1.0, x0, n, h), V)
    jauh = jarak(sumbu, x0) > 0.2
    e = np.abs(u - green(sumbu, x0, L, 0.02))[jauh].max()
    um = u[tuple(int(x0[a] / h[a]) for a in range(3))]
    keluar = -lap3(u, h, bc).sum() * np.prod(h)
    orde = "    " if lama is None else \
        f"{np.log(lama / e) / np.log(3):4.2f}"
    g = (um - w0) * h[0]
    print(f"{N:3d}    {e:.3e}    {orde}   {um:9.5f}    {g:.6f}"
          f"   {1 / (4 * np.pi * g):.5f}   {keluar:.10f}")
    lama = e

# 2) Hukum Gauss pada kotak di dalam balok
def flux(u, h, a, b):
    """Flux keluar dari kotak sel a[i] <= indeks < b[i]."""
    total = 0.0
    for s in range(3):
        w = np.moveaxis(u, s, 0)
        i, j = [t for t in range(3) if t != s]
        iris = (slice(a[i], b[i]), slice(a[j], b[j]))
        total += h[i] * h[j] / h[s] * (
            (w[b[s] - 1] - w[b[s]])[iris].sum()
            + (w[a[s]] - w[a[s] - 1])[iris].sum())
    return total

print("flux dari kotak yang memuat muatan:   "
      f"{flux(u, h, (15, 30, 12), (40, 50, 33)):.12f}")
print("flux dari kotak yang tidak memuatnya: "
      f"{abs(flux(u, h, (40, 30, 12), (60, 50, 33))):.12f}")

# 3) Muatan di sembarang tempat
x1 = (0.3, 0.55, 0.25)
print("muatan di (0.3, 0.55, 0.25): galat maks r > 0.2")
for nama, taruh in (("sel terdekat", terdekat), ("trilinear", sebar)):
    e = []
    for N in (12, 24, 48, 96):
        n, sumbu, h, lam, V = siapkan(N)
        v = terapkan(-1 / lam, taruh(1.0, x1, n, h), V)
        jauh = jarak(sumbu, x1) > 0.2
        e.append(np.abs(v - green(sumbu, x1, L, 0.02))[jauh].max())
    print(f"  {nama:12s} ", "  ".join(f"{q:.2e}" for q in e))

# 4) Gambar: irisan, hukum 1/r, dan u di sekitar muatan
n, sumbu, h, lam, V = siapkan(81)
r = jarak(sumbu, x0)
k = int(x0[2] / h[2])
fig, ax = plt.subplots(1, 2, figsize=(4.843, 2.4),
                       width_ratios=(1, 1.35))
c = ax[0].contourf(sumbu[0], sumbu[1], u[:, :, k].T, cmap="magma",
                   levels=np.geomspace(0.003, 3, 13), extend="max",
                   norm="log")
ax[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
          title="$u$, irisan lewat muatan")
ax[0].set_facecolor("k")                      # u < 0.003
fig.colorbar(c, ax=ax[0], ticks=[0.01, 0.1, 1])
pilih = np.random.default_rng(0).permutation(u.size)[:4000]
ax[1].loglog(r.ravel()[pilih], u.ravel()[pilih], ".", ms=1.5,
             rasterized=True, label="semua arah")
ax[1].loglog(r[:, int(x0[1] / h[1]), k], u[:, int(x0[1] / h[1]), k],
             "C1.", ms=3, label="sepanjang $x$")
rr = np.geomspace(0.004, 1.2, 50)
ax[1].loglog(rr, 1 / (4 * np.pi * rr), "k-", lw=0.7,
             label=r"$1/(4\pi r)$")
ax[1].set(xlabel="$r$", title="$u$", ylim=(1e-3, 20))
ax[1].legend()
fig.savefig("../gambar/bab25_muatan.pdf")
