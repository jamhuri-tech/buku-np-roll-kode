import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve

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

def matriks_9warna(op, nx, ny):
    """Matriks sparse operator linier 9 titik dari 9 penerapan op."""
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

def f(t, y, bentuk, h):
    """u_t = lap u + 1 di persegi dengan u = 0 di keempat sisi."""
    u = y.reshape(bentuk)
    xm, xp = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    ym, yp = np.roll(u, 1, axis=1), np.roll(u, -1, axis=1)
    xm[0, :] = xp[-1, :] = ym[:, 0] = yp[:, -1] = 0.0
    return ((xm + xp + ym + yp - 4 * u) / h**2 + 1).ravel()

def henti(f, tol):
    """Event yang berhenti saat max |f| turun ke tol."""
    def tunak(t, y, *args):
        return np.abs(f(t, y, *args)).max() - tol
    tunak.terminal = True
    return tunak

N = 40
h, bentuk = 1 / N, (N - 1, N - 1)
geseran = [(1, 0), (-1, 0), (1, 1), (-1, 1)]
pola = pola_roll(bentuk, geseran, periodik=False)
b = f(0, np.zeros(pola.shape[0]), bentuk, h)
A = matriks_9warna(lambda u: (f(0, u.ravel(), bentuk, h)
                              - b).reshape(bentuk), *bentuk)
print("pola sama dengan entri tak nol A:",
      (pola != (A != 0).astype(float)).nnz == 0)
u_tunak = spsolve(A.tocsc(), -b)
for nama, opsi in (("jac_sparsity", {"jac_sparsity": pola}),
                   ("jac", {"jac": A.tocsc()})):
    sol = solve_ivp(f, (0, 10), 0 * b, method="BDF", args=(bentuk, h),
                    events=henti(f, 1e-6), rtol=1e-8, atol=1e-10,
                    **opsi)
    print(f"{nama:12s} status {sol.status}, berhenti t = {sol.t[-1]:.3f},"
          f" galat {np.abs(sol.y[:, -1] - u_tunak).max():.1e}")
