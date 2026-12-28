import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp

# 1) Perkiraan biaya Jacobian padat untuk grid N^d (float64)
print(" d     N    unknown n  memori 8n^2   f per J   LU (2/3)n^3")
for d, N in [(1, 1000), (2, 100), (2, 256), (2, 512), (3, 64),
             (3, 128)]:
    n = N**d
    mem = 8.0 * n**2
    satuan = [(1e12, "TB"), (1e9, "GB"), (1e6, "MB"), (1e3, "kB")]
    b, nama = next((b, s) for b, s in satuan if mem >= b)
    print(f"{d:2d}  {N:4d}  {n:11,d}  {mem / b:8.1f} {nama}  "
          f"{n + 1:8,d}  {2 / 3 * n**3:9.1e} flop")

# 2) Pengukuran: panas 2D periodik, BDF dengan dan tanpa jac_sparsity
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

def lap2(u, dx, dy):
    """Laplacian 5 titik 2D periodik."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def f(t, v, shape, h, D, hitung):
    """u_t = D lap u pada grid periodik; hitung[0] = jumlah panggilan."""
    hitung[0] += 1
    return (D * lap2(v.reshape(shape), h, h)).ravel()

print()
print("  n  unknown  pola    njev  nfev  panggilan  per Jacobian")
for n in [10, 20, 40]:
    h = 1.0 / n
    x = np.arange(n) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    pola = pola_roll(X.shape, [(1, 0), (-1, 0), (1, 1), (-1, 1)])
    for nama, js in [("padat", None), ("roll", pola)]:
        hitung = [0]
        s = solve_ivp(f, (0, 1), u0.ravel(), method="BDF", rtol=1e-6,
                      atol=1e-9, jac_sparsity=js,
                      args=(X.shape, h, 0.1, hitung))
        per = (hitung[0] - s.nfev) / s.njev
        print(f"{n:3d}  {X.size:6d}  {nama:6s}  {s.njev:4d}  "
              f"{s.nfev:4d}  {hitung[0]:8d}  {per:8.1f}")
