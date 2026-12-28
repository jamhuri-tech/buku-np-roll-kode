import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

def geser_2d(u, s, axis, sisi, xs, ys, h):
    """np.roll(u, s, axis), lalu koreksi tepi yang datang dari batas.

    sisi: ("P", None) periodik; ("D", g) nilai u; ("N", p) turunan
    arah +x atau +y; ("R", (beta, u_inf)) dengan -u_n = beta (u -
    u_inf). g dan p: bilangan atau fungsi g(x, y). xs, ys: koordinat
    entri u. s = 1 tetangga minus (kiri, bawah), s = -1 tetangga plus.
    """
    v = np.roll(u, s, axis=axis)
    jenis, data = sisi
    if jenis == "P":
        return v
    tepi, cermin = (0, 1) if s == 1 else (-1, -2)
    w, u0 = np.moveaxis(v, axis, 0), np.moveaxis(u, axis, 0)
    c = (xs, ys)[axis]
    letak = c[tepi] - s * h if jenis == "D" else c[tepi]
    xb, yb = (letak, ys) if axis == 0 else (xs, letak)
    nilai = data(xb, yb) if callable(data) else data
    if jenis == "D":
        w[tepi] = nilai
    elif jenis == "N":
        w[tepi] = u0[cermin] - s * 2 * h * nilai
    else:
        beta, u_inf = data
        w[tepi] = u0[cermin] - 2 * h * beta * (u0[tepi] - u_inf)
    return v

def koreksi_batas_2d(u, x, y, bc):
    """Tetangga xm, xp, ym, yp dengan koreksi keempat sisi.

    bc = (kiri, kanan, bawah, atas); x, y: koordinat titik disimpan.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (geser_2d(u, 1, 0, bc[0], x, y, dx),
            geser_2d(u, -1, 0, bc[1], x, y, dx),
            geser_2d(u, 1, 1, bc[2], x, y, dy),
            geser_2d(u, -1, 1, bc[3], x, y, dy))

def diagonal_2d(u, x, y, bc):
    """Tetangga diagonal [xm ym, xm yp, xp ym, xp yp]: x dulu, lalu y."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    hasil = []
    for s, sisi in ((1, bc[0]), (-1, bc[1])):
        v = geser_2d(u, s, 0, sisi, x, y, dx)
        xs = x - s * dx                      # letak entri v pada x
        hasil += [geser_2d(v, 1, 1, bc[2], xs, y, dy),
                  geser_2d(v, -1, 1, bc[3], xs, y, dy)]
    return hasil

def lap5_bc(u, x, y, bc):
    """Laplacian 5 titik dengan kondisi batas bc."""
    xm, xp, ym, yp = koreksi_batas_2d(u, x, y, bc)
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (xm - 2 * u + xp) / dx**2 + (ym - 2 * u + yp) / dy**2

def lap9_bc(u, x, y, bc):
    """Laplacian 9 titik kompak dengan kondisi batas bc, dx = dy."""
    h = x[1] - x[0]
    sisi = sum(koreksi_batas_2d(u, x, y, bc))
    sudut = sum(diagonal_2d(u, x, y, bc))
    return (4 * sisi + sudut - 20 * u) / (6 * h**2)

def matriks_9warna(op, nx, ny):
    """Matriks sparse operator linear 9 titik dari 9 penerapan op."""
    i, k = np.indices((nx, ny))
    warna = (i + 3 * k) % 9
    baris, kolom, nilai = [], [], []
    for c in range(9):
        a = op((warna == c).astype(float))
        d = (c - warna + 4) % 9 - 4          # d = di + 3 dk
        di = (d + 1) % 3 - 1
        dk = (d - di) // 3
        ok = (a != 0) & (i + di >= 0) & (i + di < nx) \
            & (k + dk >= 0) & (k + dk < ny)
        baris.append((i * ny + k)[ok])
        kolom.append(((i + di) * ny + k + dk)[ok])
        nilai.append(a[ok])
    return sparse.csr_matrix((np.concatenate(nilai),
                              (np.concatenate(baris),
                               np.concatenate(kolom))),
                             shape=(nx * ny, nx * ny))

def poisson(lap, rhs, x, y, bc, bc0):
    """Selesaikan lap(u) = rhs; bc0 = bc dengan data nol."""
    nx, ny = x.size, y.size
    A = matriks_9warna(lambda v: lap(v, x, y, bc0), nx, ny)
    b = rhs - lap(np.zeros((nx, ny)), x, y, bc)       # pindah data
    return spsolve(A.tocsc(), b.ravel()).reshape(nx, ny)

um = lambda x, y: np.exp(x * y)                   # solusi manufaktur
f = lambda x, y: (x**2 + y**2) * np.exp(x * y)    # f = lap u
g = lambda x, y: (4 + 8 * x * y + (x**2 + y**2)**2) * np.exp(x * y)
sudut0 = lambda x, y: np.where((np.isclose(x, 0) | np.isclose(x, 1))
                               & (np.isclose(y, 0) | np.isclose(y, 1)),
                               0.0, um(x, y))     # data salah di sudut
D, D0 = ("D", um), ("D", 0.0)
kasus = {"5 titik": (lap5_bc, 0, (D,) * 4),
         "9 titik": (lap9_bc, 0, (D,) * 4),
         "9 titik + koreksi": (lap9_bc, 1, (D,) * 4),
         "sudut salah": (lap9_bc, 1, (("D", sudut0),) * 4),
         "kiri Neumann": (lap9_bc, 1,
                          (("N", lambda x, y: y),) + (D,) * 3)}

print("periksa sudut (N = 4, kiri bawah):")
x = y = np.arange(1, 4) / 4
dg = diagonal_2d(np.zeros((3, 3)), x, y, (D,) * 4)
print("  xm ym[0, 0] =", dg[0][0, 0], " u(0, 0) =", um(0.0, 0.0))
print("  xp yp[-1, -1] =", round(dg[3][-1, -1], 6),
      " u(1, 1) =", round(um(1.0, 1.0), 6))
x = y = np.arange(1, 8) / 8
op = lambda v: lap9_bc(v, x, y, (D0,) * 4)
A = matriks_9warna(op, 7, 7)
v = np.random.default_rng(1).standard_normal((7, 7))
beda = np.abs(A @ v.ravel() - op(v).ravel()).max()
print(f"periksa matriks (N = 8): nnz = {A.nnz}, |A v - op(v)| = "
      f"{beda:.1e}")

galat = {nama: [] for nama in kasus}
hh = []
for N in [8, 16, 32, 64]:
    h = 1.0 / N
    hh.append(h)
    for nama, (lap, kor, bc) in kasus.items():
        x0 = 0 if bc[0][0] == "N" else 1
        x, y = np.arange(x0, N) * h, np.arange(1, N) * h
        X, Y = np.meshgrid(x, y, indexing="ij")
        rhs = f(X, Y) + kor * h**2 / 12 * g(X, Y)
        bc0 = tuple((jenis, 0.0) for jenis, _ in bc)
        u = poisson(lap, rhs, x, y, bc, bc0)
        galat[nama].append(np.abs(u - um(X, Y)).max())
        if N == 32 and nama == "sudut salah":
            peta = (X, Y, u - um(X, Y))
print("kasus               N=8       N=16      N=32      N=64")
for nama, e in galat.items():
    e = np.array(e)
    print(f"{nama:18s}" + "".join(f"  {v:.2e}" for v in e))
    print(" " * 18 + "  orde    " + "  ".join(
        f"{v:8.2f}" for v in np.log2(e[:-1] / e[1:])))

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2),
                        width_ratios=[1.15, 1])
for (nama, e), gaya in zip(galat.items(), ["o-", "s-", "^-", "v--",
                                           "x-."]):
    axs[0].loglog(hh, e, gaya, ms=3, label=nama)
axs[0].set_xlabel("$h$")
axs[0].set_ylabel("galat maksimum")
axs[0].set_xticks(hh, ["1/8", "1/16", "1/32", "1/64"])
axs[0].minorticks_off()
axs[0].set_ylim(1e-10, 1e4)
axs[0].legend(fontsize=6, loc="upper left", ncol=2)
X, Y, e = peta
pc = axs[1].pcolormesh(X, Y, np.abs(e), cmap="magma",
                       shading="nearest", norm=LogNorm(1e-3, 0.2),
                       rasterized=True)
axs[1].set_aspect("equal")
axs[1].set_xlabel("$x$")
axs[1].set_ylabel("$y$")
axs[1].set_title("$|$galat$|$, sudut salah, $N=32$")
fig.colorbar(pc, ax=axs[1], shrink=0.8)
fig.savefig("../gambar/bab15_batas.pdf")
