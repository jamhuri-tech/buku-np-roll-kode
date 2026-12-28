import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve, eigsh
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt

def jaring(n):
    """Segitiga di cakram satuan (n cincin), dipetakan ke bunga."""
    z = [np.zeros(1, complex)]
    for i in range(1, n + 1):
        z.append(i / n * np.exp(2j * np.pi * np.arange(6 * i) / (6 * i)))
    z = np.concatenate(z)
    seg = Delaunay(np.c_[z.real, z.imag]).simplices
    w = z + 0.12 * z**6
    tepi = len(z) - 6 * n + np.arange(6 * n)     # simpul di dinding
    return np.c_[w.real, w.imag], seg, tepi

def rakit(p, seg):
    """Matriks kekakuan K dan massa terkumpul m untuk segitiga P1."""
    a, b, c = (p[seg[:, i]] for i in range(3))
    d = np.stack([c - b, a - c, b - a], axis=1)  # sisi di depan simpul
    luas = 0.5 * np.abs(d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0])
    ke = np.einsum("eik,ejk->eij", d, d) / (4 * luas[:, None, None])
    baris = np.repeat(seg, 3, axis=1).ravel()
    kolom = np.tile(seg, (1, 3)).ravel()
    K = coo_matrix((ke.ravel(), (baris, kolom))).tocsr()
    m = np.bincount(seg.ravel(), np.repeat(luas / 3, 3))
    return K, m

def lap2(u, h):
    """Laplacian 5 titik periodik dari Bab 3."""
    return (np.roll(u, -1, 0) + np.roll(u, 1, 0) + np.roll(u, -1, 1)
            + np.roll(u, 1, 1) - 4 * u) / h**2

# 1. Segitiga siku-siku di grid persegi periodik: kembali ke np.roll
N, h = 16, 1 / 16
no = np.arange(N * N).reshape(N, N)
ka, at = np.roll(no, -1, 0), np.roll(no, -1, 1)
ka_at = np.roll(ka, -1, 1)
seg = np.r_[np.c_[no.ravel(), ka.ravel(), ka_at.ravel()],
            np.c_[no.ravel(), ka_at.ravel(), at.ravel()]]
sudut = h * np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]])
K = 0
for k in range(2):
    s = seg[k * N * N:(k + 1) * N * N]
    ke = rakit(sudut[k], np.array([[0, 1, 2]]))[0].toarray()
    for i in range(3):
        for j in range(3):
            K = K + coo_matrix((np.full(N * N, ke[i, j]),
                                (s[:, i], s[:, j])), shape=(N * N,) * 2)
u = np.random.default_rng(0).random((N, N))
beda = K @ u.ravel() + h**2 * lap2(u, h).ravel()
print(f"K u + h^2 lap2(u): maks {np.abs(beda).max():.1e}")

# 2. -lap u + u = s di dalam bunga, u_n = g di dinding
def um(x, y):
    return np.exp(x / 2) * np.cos(y)

def grad_um(x, y):
    e = np.exp(x / 2)
    return 0.5 * e * np.cos(y), -e * np.sin(y)

def sumber(x, y):
    return 1.75 * um(x, y)             # lap um = (1/4 - 1) um

def fem(n):
    """Elemen hingga P1, n cincin; galat maksimum dan rms."""
    p, seg, tepi = jaring(n)
    K, m = rakit(p, seg)
    b = m * sumber(*p.T)
    q = np.roll(tepi, -1)              # sisi dinding: tepi[i] ke q[i]
    d = p[q] - p[tepi]
    gx, gy = grad_um(*(0.5 * (p[q] + p[tepi])).T)
    panas = gx * d[:, 1] - gy * d[:, 0]          # (grad u . n) * panjang
    np.add.at(b, tepi, 0.5 * panas)
    np.add.at(b, q, 0.5 * panas)
    u = spsolve((K + diags(m)).tocsc(), b)
    e = u - um(*p.T)
    return p, seg, tepi, u, np.abs(e).max(), np.sqrt(m @ e**2 / m.sum())

def dinding(n=4000):
    """Titik di dinding bunga dan normal luarnya."""
    z = np.exp(2j * np.pi * np.arange(n) / n)
    arah = z * (1 + 0.72 * z**5)
    return z + 0.12 * z**6, arah / np.abs(arah)

def tangga(N):
    """Masker tangga: flux g dipasang di setiap sisi sel dinding."""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    h = 2.4 / N
    x = -1.2 + (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    w, nr = dinding()
    dalam = Path(np.c_[w.real, w.imag]).contains_points(
        np.c_[X.ravel(), Y.ravel()]).reshape(N, N)
    no = np.full((N, N), -1)
    no[dalam] = np.arange(dalam.sum())
    diag, b = np.ones(dalam.sum()), sumber(X, Y)[dalam]
    pohon, panjang, isi = cKDTree(np.c_[w.real, w.imag]), 0.0, []
    for ax, s in ((0, 1), (0, -1), (1, 1), (1, -1)):
        tetangga = np.roll(no, -s, axis=ax)[dalam]
        buka = tetangga >= 0
        diag += buka / h**2
        isi.append((no[dalam][buka], tetangga[buka]))
        xs = X[dalam][~buka] + (ax == 0) * s * h / 2
        ys = Y[dalam][~buka] + (ax == 1) * s * h / 2
        i = pohon.query(np.c_[xs, ys])[1]        # titik dinding terdekat
        gx, gy = grad_um(w[i].real, w[i].imag)
        b[~buka] += (gx * nr[i].real + gy * nr[i].imag) / h
        panjang += h * (~buka).sum()
    i, j = np.concatenate(isi, axis=1)
    A = diags(diag) - coo_matrix((np.full(len(i), 1 / h**2), (i, j)),
                                 shape=(len(diag),) * 2)
    u = spsolve(A.tocsc(), b)
    e = np.abs(u - um(X, Y)[dalam]).max()
    return X, Y, dalam, u, e, panjang

w = dinding()[0]
keliling = np.abs(np.roll(w, -1) - w).sum()
print(f"keliling bunga {keliling:.4f}")
print("elemen hingga                       tangga")
print("  n  simpul   maks orde     rms orde    N    maks  keliling")
e_fem, e_tg, h_fem, h_tg = [], [], [], []
for n, N in ((8, 16), (16, 32), (32, 64), (64, 128)):
    p, seg, tepi, u, *e = fem(n)
    *_, ut, et, panjang = tangga(N)
    o = np.log2(np.array(e_fem[-1]) / e) if e_fem else [np.nan] * 2
    print(f"{n:3d} {len(p):7d} {e[0]:.1e} {o[0]:4.2f} {e[1]:.1e} "
          f"{o[1]:4.2f} {N:4d} {et:.1e}  {panjang:7.4f}")
    e_fem.append(e)
    e_tg.append(et)
    h_fem.append(len(p)**-0.5)
    h_tg.append(len(ut)**-0.5)

# 3. Panas di dalam bunga yang terisolasi: M u' = -K u
p, seg, tepi = jaring(32)
K, m = rakit(p, seg)
J = -diags(1 / m) @ K

def f(t, u, J):
    return J @ u

u0 = np.exp(-((p[:, 0] - 0.6)**2 + p[:, 1]**2) / 0.05)
t = np.array([0, 0.02, 0.2, 1.0, 1.5])
sol = solve_ivp(f, (0, 1.5), u0, method="BDF", args=(J,), jac=J,
                t_eval=t, rtol=1e-7, atol=1e-10)
kalor = m @ sol.y
print(f"kalor awal {kalor[0]:.6f}, perubahan relatif "
      f"{np.abs(kalor / kalor[0] - 1).max():.1e}")
rata = kalor[0] / m.sum()
sisa = np.sqrt(m @ (sol.y - rata)**2)
lam = np.sort(eigsh(K, 4, diags(m).tocsc(), sigma=-1)[0])
print(f"laju luruh {np.log(sisa[3] / sisa[4]) / 0.5:.4f}, "
      f"nilai eigen terkecil {lam[1]:.4f}")

# Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 1.9),
                       width_ratios=(1, 1, 1.05))
pk, sk, _ = jaring(8)
ax[0].triplot(*pk.T, sk, color="C0", lw=0.4)
ax[0].set_title(f"{len(sk)} segitiga")
X, Y, dalam, *_ = tangga(24)
ax[1].pcolormesh(X, Y, np.where(dalam, 1.0, np.nan), cmap="Blues",
                 vmin=0, vmax=3, edgecolors="C0", lw=0.2)
ax[1].plot(w.real, w.imag, "C3", lw=0.9)
ax[1].set_title("tangga, $N=24$")
for a in ax[:2]:
    a.set(aspect="equal", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
    a.axis("off")
e_fem = np.array(e_fem)[:, 0]
ax[2].loglog(h_tg, e_tg, "s-", ms=3, label="tangga")
ax[2].loglog(h_fem, e_fem, "o-", ms=3, label="P1")
g = np.array([h_fem[-1], h_fem[0]])
ax[2].loglog(g, 0.5 * e_fem[0] * (g / g[1])**2, "k:", lw=0.7)
ax[2].set(xlabel=r"(banyak \textit{unknown})$^{-1/2}$",
          title="galat maksimum")
ax[2].legend()
fig.savefig("../gambar/bab27_fem.pdf")

fig, ax = plt.subplots(1, 4, figsize=(4.843, 1.45))
for a, k in zip(ax, range(4)):
    im = a.tripcolor(*p.T, seg, sol.y[:, k], shading="gouraud",
                     cmap="inferno", rasterized=True)
    a.plot(w.real, w.imag, "k", lw=0.5)
    a.set(aspect="equal", title=f"$t={t[k]:g}$")
    a.axis("off")
    fig.colorbar(im, ax=a, orientation="horizontal", aspect=12)
fig.savefig("../gambar/bab27_fem_panas.pdf")
