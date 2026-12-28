import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def lap2(u, dx, dy):
    """Laplacian 5 titik, batas periodik di kedua sumbu."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def f(t, y, shape, h, eps):
    """Cahn--Hilliard 2D periodik u_t = lap(u^3 - u - eps^2 lap u)."""
    u = y.reshape(shape)
    mu = u**3 - u - eps**2 * lap2(u, h, h)
    return lap2(mu, h, h).ravel()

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

def energi(u, h, eps):
    """Energi bebas diskret 2D dengan beda maju periodik."""
    gx = (np.roll(u, -1, axis=0) - u) / h
    gy = (np.roll(u, -1, axis=1) - u) / h
    return h**2 * np.sum(0.25 * (u**2 - 1)**2
                         + 0.5 * eps**2 * (gx**2 + gy**2))

n, eps = 64, 0.02
h = 1.0 / n
shape = (n, n)
lap = pola_roll(shape, [(1, 0), (-1, 0), (1, 1), (-1, 1)])
pola = lap @ lap                        # pola lap(lap(u)): 13 titik
pola.data[:] = 1.0
print(f"unknown {n * n}, nnz per baris: lap {lap.nnz // (n * n)}, "
      f"lap(lap) {pola.nnz // (n * n)}")
acak = np.random.default_rng(1).standard_normal(shape)
u0 = 0.05 * (acak - acak.mean())
t_gambar = [0.0, 0.005, 0.01, 0.05]
sol = solve_ivp(f, (0, t_gambar[-1]), u0.ravel(), args=(shape, h, eps),
                method="BDF", jac_sparsity=pola, rtol=1e-6, atol=1e-8,
                t_eval=t_gambar)
print(f"BDF: nfev {sol.nfev}, njev {sol.njev}")
for k, t in enumerate(sol.t):
    u = sol.y[:, k].reshape(shape)
    print(f"t = {t:5.3f}: massa {h**2 * u.sum():+.1e}, "
          f"e_h {energi(u, h, eps):.5f}, min/maks {u.min():+.3f}"
          f"/{u.max():+.3f}")

fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.45))
for k, ax in enumerate(axs):
    ax.pcolormesh(sol.y[:, k].reshape(shape).T, cmap="RdBu_r",
                  vmin=-1, vmax=1, rasterized=True)
    ax.set(aspect="equal", xticks=[], yticks=[],
           title=f"$t={sol.t[k]:g}$")
fig.savefig("../gambar/bab10_ch2d.pdf")
