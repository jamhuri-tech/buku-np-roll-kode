import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
from scipy.special import gamma
import matplotlib.pyplot as plt

def tetangga(w):
    """[kiri, kanan, bawah, atas] dengan np.roll."""
    return [np.roll(w, s, axis=a) for a in (0, 1) for s in (1, -1)]

def lap_mask(u, m, g, h):
    """Laplacian 5 titik di mask m; di luar mask nilainya data g."""
    w = np.where(m, u, g)
    return np.where(m, (sum(tetangga(w)) - 4 * w) / h**2, 0.0)

def matriks_mask(m):
    """Matriks tetangga antar-titik aktif dan nomor titik aktif."""
    n = np.count_nonzero(m)
    nomor = np.full(m.shape, -1)
    nomor[m] = np.arange(n)
    T = sparse.csr_matrix((n, n))
    for t in tetangga(nomor):
        ok = m & (t >= 0)
        T = T + sparse.csr_matrix((np.ones(np.count_nonzero(ok)),
                                   (nomor[ok], t[ok])), shape=(n, n))
    return T, nomor

def f(t, v, m, h, D, g):
    """Panas di titik aktif: v = u[m]; g(t) data di luar mask."""
    u = np.zeros(m.shape)
    u[m] = v
    return D * lap_mask(u, m, g(t), h)[m]

def pelat(N):
    """Grid pelat [0, 1]^2, mask, dan letak lubang [3/8, 5/8]^2."""
    x = np.arange(N + 1) / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    i, k = np.indices(X.shape)
    lubang = (abs(8 * i - 4 * N) <= N) & (abs(8 * k - 4 * N) <= N)
    m = (i > 0) & (i < N) & (k > 0) & (k < N) & ~lubang
    return X, Y, m, lubang

def jalankan(m, h, D, g, u0, t_eval):
    """BDF pada titik aktif dengan pola Jacobian dari mask."""
    pola = matriks_mask(m)[0] + sparse.identity(np.count_nonzero(m))
    return solve_ivp(f, (0, t_eval[-1]), u0[m], method="BDF",
                     t_eval=t_eval, args=(m, h, D, g), rtol=1e-7,
                     atol=1e-9, jac_sparsity=pola)

def arus(u, m, di_luar, g):
    """Jumlah flux ke titik aktif dari titik pasif di_luar (D = 1)."""
    w = np.where(m, u, g)
    return sum(np.sum((wt - w)[m & lt])
               for wt, lt in zip(tetangga(w), tetangga(di_luar)))

D = 0.1
eksak = lambda t, X, Y: np.exp(-13 * D * t) * np.sin(2 * X + 0.3) \
    * np.cos(3 * Y)
print("uji orde: data batas eksak di sisi luar dan di lubang, t = 1")
print("   N   aktif   nfev  galat maks  orde")
lama = None
for N in (16, 32, 64):
    X, Y, m, lubang = pelat(N)
    sol = jalankan(m, 1 / N, D, lambda t: eksak(t, X, Y),
                   eksak(0, X, Y), np.array([1.0]))
    e = np.abs(sol.y[:, -1] - eksak(1.0, X, Y)[m]).max()
    o = "" if lama is None else f"{np.log2(lama / e):.2f}"
    print(f"{N:4d}  {m.sum():6d}  {sol.nfev:5d}  {e:.3e}   {o}")
    lama = e

N, t_eval = 64, np.array([0.0, 0.02, 0.1, 0.3, 1.0, 3.0])
X, Y, m, lubang = pelat(N)
g = 1.0 * lubang                           # 1 di pipa, 0 di sisi luar
sol = jalankan(m, 1 / N, D, lambda t: g, 0.0 * X, t_eval)
print("pipa panas: neraca kalor, N = 64")
print("   t     maks u   masuk    keluar   dE/dt    selisih")
bingkai = []
for k, t in enumerate(t_eval):
    u = np.where(m, 0.0, g)
    u[m] = sol.y[:, k]
    masuk = D * arus(u, m, lubang, g)
    keluar = -D * arus(u, m, ~m & ~lubang, g)
    dE = f(t, u[m], m, 1 / N, D, lambda t: g).sum() / N**2
    print(f"{t:5.2f}  {u[m].max():.4f}  {masuk:7.4f}  {keluar:7.4f}"
          f"  {dE:7.4f}  {masuk - keluar - dE:8.0e}")
    bingkai.append(u)

print("tunak: kalor per satuan panjang pipa dibagi D")
q = []
for N in (16, 32, 64, 128, 256):
    X, Y, m, lubang = pelat(N)
    T, nomor = matriks_mask(m)
    A = 4 * sparse.identity(T.shape[0]) - T
    g = 1.0 * lubang
    u = np.zeros(m.shape)
    u[m] = spsolve(A.tocsc(), sum(tetangga(g))[m])
    q.append(arus(u, m, lubang, g))
    p = 2**(4 / 3)
    ek = "" if len(q) < 2 else f"{(p * q[-1] - q[-2]) / (p - 1):.5f}"
    print(f"  N = {N:3d}  {q[-1]:.5f}  ekstrapolasi {ek}")
rasio = 4 * 16 * np.pi**2 / gamma(0.25)**4
print(f"  rumus dua lingkaran setara  {2 * np.pi / np.log(rasio):.4f}")

X, Y, m, lubang = pelat(64)
fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.65), sharey=True)
for ax, k in zip(axs, (1, 2, 3, 5)):
    w = np.where(lubang, np.nan, bingkai[k])
    pc = ax.pcolormesh(X, Y, w, vmin=0, vmax=1, cmap="magma",
                       shading="nearest", rasterized=True)
    ax.contour(X, Y, bingkai[k], levels=np.arange(0.1, 1, 0.2),
               colors="w", linewidths=0.4)
    ax.set(aspect="equal", xlabel="$x$", xticks=[0, 0.5, 1],
           title=f"$t={t_eval[k]:g}$")
axs[0].set_ylabel("$y$")
fig.colorbar(pc, ax=axs, shrink=0.75, label="$u$")
fig.savefig("../gambar/bab20_pelat.pdf")
