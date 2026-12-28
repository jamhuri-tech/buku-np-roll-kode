import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize._numdiff import group_columns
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

def lap_d(u, dx, dy):
    """Laplacian 5 titik, Dirichlet homogen di keempat sisi."""
    xm = np.roll(u, 1, axis=0)
    xp = np.roll(u, -1, axis=0)
    ym = np.roll(u, 1, axis=1)
    yp = np.roll(u, -1, axis=1)
    xm[0, :] = 0.0
    xp[-1, :] = 0.0
    ym[:, 0] = 0.0
    yp[:, -1] = 0.0
    return (xm - 2 * u + xp) / dx**2 + (ym - 2 * u + yp) / dy**2

def f(t, v, shape, dx, dy, hitung):
    """u_t = lap u; hitung[0] mencatat banyaknya panggilan."""
    hitung[0] += 1
    return lap_d(v.reshape(shape), dx, dy).ravel()

nx, ny = 4, 3                                  # N_x = 5, N_y = 4
kolom = [lap_d(e.reshape(nx, ny), 1.0, 1.0).ravel()
         for e in np.eye(nx * ny)]
A = np.column_stack(kolom).astype(int)
print("A (dx = dy = 1), baris r = i * ny + k:")
for baris in A:
    print(" ".join(f"{a:2d}" for a in baris))
dx, dy = 1 / 5, 1 / 4
tri = lambda n, h: sparse.diags([1, -2, 1], [-1, 0, 1],
                                shape=(n, n)) / h**2
K = (sparse.kron(tri(nx, dx), sparse.eye(ny))
     + sparse.kron(sparse.eye(nx), tri(ny, dy)))
B = np.column_stack([lap_d(e.reshape(nx, ny), dx, dy).ravel()
                     for e in np.eye(nx * ny)])
print(f"|A_op - (A_x kron I + I kron A_y)| = {np.abs(B - K).max():.1e}")

lima = [(1, 0), (-1, 0), (1, 1), (-1, 1)]
sembilan = lima + [((a, b), (0, 1)) for a in (1, -1) for b in (1, -1)]

def cek_warna(P, warna):
    """Banyak kolom berwarna sama terbanyak dalam satu baris P."""
    G = sparse.csr_matrix((np.ones(warna.size), (np.arange(warna.size),
                                                 warna.ravel())))
    return int((P @ G).max())

for n in (30, 31):
    i, k = np.indices((n, n))
    for nama, geser, warna in [("5 titik", lima, (i + 2 * k) % 5),
                               ("9 titik", sembilan, (i + 3 * k) % 9)]:
        for periodik in (False, True):
            if nama == "9 titik" and not periodik:
                T = pola_roll((n,), [(1, 0), (-1, 0)], False)
                P = sparse.kron(T, T)
            else:
                P = pola_roll((n, n), geser, periodik)
            print(f"n={n} {nama} periodik={str(periodik):5s} nnz "
                  f"{P.nnz:4d}  maks {cek_warna(P, warna)}  "
                  f"group_columns {group_columns(P).max() + 1}")

print("  m     jac_sparsity  nfev  njev  nlu  panggilan f  galat")
for N, pakai in [(32, False), (32, True), (64, True)]:
    h = 1 / N
    x = np.arange(1, N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    u0 = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    hitung = [0]
    opsi = {"jac_sparsity": pola_roll(X.shape, lima, False)} \
        if pakai else {}
    s = solve_ivp(f, (0, 0.05), u0.ravel(), method="BDF", rtol=1e-6,
                  atol=1e-9, args=(X.shape, h, h, hitung), **opsi)
    lam = 4 / h**2 * (np.sin(np.pi * h / 2)**2 + np.sin(np.pi * h)**2)
    e = np.abs(s.y[:, -1] - u0.ravel() * np.exp(-lam * 0.05)).max()
    print(f"{X.size:5d}  {'ya' if pakai else 'tidak':>12s}  "
          f"{s.nfev:4d}  {s.njev:4d}  {s.nlu:3d}  {hitung[0]:11d}  "
          f"{e:.1e}")

n = 6
pola = [("Dirichlet, 5 titik", pola_roll((n, n), lima, False)),
        ("periodik, 5 titik", pola_roll((n, n), lima, True)),
        ("Dirichlet, 9 titik",
         sparse.kron(pola_roll((n,), [(1, 0), (-1, 0)], False),
                     pola_roll((n,), [(1, 0), (-1, 0)], False)))]
fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.8))
for ax, (judul, P) in zip(axs, pola):
    ax.spy(P, markersize=1.3, color="k")
    for b in range(1, n):
        ax.axhline(b * n - 0.5, color="C0", lw=0.3)
        ax.axvline(b * n - 0.5, color="C0", lw=0.3)
    ax.set_title(f"{judul}, nnz {P.nnz}")
    ax.set_xticks([0, 12, 24, 35])
    ax.set_yticks([0, 12, 24, 35])
    ax.tick_params(labelsize=7, top=False, labeltop=False,
                   labelbottom=True)
fig.savefig("../gambar/bab15_pola.pdf")
