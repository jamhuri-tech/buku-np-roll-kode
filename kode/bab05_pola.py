import numpy as np
from scipy import sparse
import matplotlib.pyplot as plt

def matriks_geser(kol):
    """Matriks sparse G: (G @ v)[r] = v[kol.flat[r]]; kol < 0 -> 0."""
    k = np.ravel(kol)
    r = np.arange(k.size)
    sah = k >= 0
    return sparse.csr_matrix((np.ones(sah.sum()), (r[sah], k[sah])),
                             shape=(k.size, k.size))

def pola_roll(shape, geseran, periodik=True):
    """jac_sparsity dari daftar geseran (s, axis) np.roll di dalam f."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    J = sparse.identity(idx.size, format="csr")
    for s, axis in geseran:
        kol = np.roll(idx, s, axis=axis)
        if not periodik:
            asal = np.indices(shape)[axis] - s
            kol[(asal < 0) | (asal >= shape[axis])] = -1
        J = J + matriks_geser(kol)
    J.data[:] = 1.0
    return J

# 1) Satu geseran = satu matriks: np.roll pada indeks, bukan pada data
N = 6
idx = np.arange(N)
u = np.random.default_rng(1).standard_normal(N)
S = matriks_geser(np.roll(idx, -1))
print("S @ u == np.roll(u, -1):", np.allclose(S @ u, np.roll(u, -1)))
print("S =")
print(S.toarray().astype(int))

# 2) Pola 1D periodik = diags dengan wrap-around
P1 = pola_roll((N,), [(1, 0), (-1, 0)])
Q1 = sparse.diags([1, 1, 1, 1, 1], [-(N - 1), -1, 0, 1, N - 1],
                  shape=(N, N))
print("pola_roll == diags wrap:", (P1 != Q1).nnz == 0)
print(P1.toarray().astype(int))
print("tanpa wrap (periodik=False):")
print(pola_roll((N,), [(1, 0), (-1, 0)], periodik=False)
      .toarray().astype(int))

# 3) 2D: Laplacian 5 titik dengan Neumann (cermin titik) di semua sisi
nx, ny, h, D = 4, 5, 0.25, 1.0
shape = (nx, ny)
geseran2 = [(1, 0), (-1, 0), (1, 1), (-1, 1)]

def f(t, v, shape, h, D):
    """Panas 2D, batas terisolasi (cermin titik) di keempat sisi."""
    u = v.reshape(shape)
    xm = np.roll(u, 1, axis=0)
    xp = np.roll(u, -1, axis=0)
    ym = np.roll(u, 1, axis=1)
    yp = np.roll(u, -1, axis=1)
    xm[0, :] = u[1, :]
    xp[-1, :] = u[-2, :]
    ym[:, 0] = u[:, 1]
    yp[:, -1] = u[:, -2]
    return (D * (xm + xp + ym + yp - 4 * u) / h**2).ravel()

def jac_beda_hingga(f, v, args, eps=1e-7):
    """Jacobian padat dengan beda maju, satu kolom per panggilan."""
    f0 = f(0.0, v, *args)
    J = np.empty((f0.size, v.size))
    for j in range(v.size):
        w = v.copy()
        w[j] += eps
        J[:, j] = (f(0.0, w, *args) - f0) / eps
    return J

def jac_analitik(shape, h, D):
    """Jacobian sparse: putar lalu koreksi pada array indeks."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    xm = np.roll(idx, 1, axis=0)
    xp = np.roll(idx, -1, axis=0)
    ym = np.roll(idx, 1, axis=1)
    yp = np.roll(idx, -1, axis=1)
    xm[0, :] = idx[1, :]
    xp[-1, :] = idx[-2, :]
    ym[:, 0] = idx[:, 1]
    yp[:, -1] = idx[:, -2]
    G = sum(matriks_geser(k) for k in (xm, xp, ym, yp))
    return D * (G - 4 * sparse.identity(idx.size)) / h**2

v = np.random.default_rng(2).standard_normal(nx * ny)
Jfd = jac_beda_hingga(f, v, (shape, h, D))
Ja = jac_analitik(shape, h, D)
P2 = pola_roll(shape, geseran2, periodik=False)
print(f"2D {nx}x{ny}: nnz Jacobian = {np.sum(np.abs(Jfd) > 1e-3)}, "
      f"nnz pola = {P2.nnz}, nnz pola periodik = "
      f"{pola_roll(shape, geseran2).nnz}")
print("pola mencakup Jacobian:",
      bool(np.all(P2.toarray()[np.abs(Jfd) > 1e-3] == 1)))
print(f"maks |J_analitik - J_beda_hingga| = "
      f"{np.abs(Ja.toarray() - Jfd).max():.1e}, D/h^2 = {D / h**2:g}")

# Gambar: empat pola
pola = [(P1, "1D periodik, $N=6$"),
        (pola_roll(shape, geseran2), "2D periodik, $4\\times5$"),
        (P2, "2D \\texttt{periodik=False}"),
        (pola_roll((2, 3, 3), [(1, 1), (-1, 1), (1, 2), (-1, 2),
                               (1, 0)]), "2 komponen, $3\\times3$")]
fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.45))
for ax, (P, judul) in zip(axs, pola):
    ax.spy(P, markersize=1.6 if P.shape[0] > 10 else 4, color="C0")
    ax.set_title(judul, fontsize=7)
    ax.set(xticks=[], yticks=[])
fig.savefig("../gambar/bab05_pola.pdf")
