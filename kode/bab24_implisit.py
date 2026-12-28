import sys
import time
import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize._numdiff import group_columns
from scipy.sparse.linalg import splu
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

def matriks_3d(shape, h, bc):
    """Matriks sparse lap3: jumlah tiga perkalian Kronecker."""
    bc = nolkan(bc)
    I = [sparse.eye(n) for n in shape]
    T = [sparse.csr_matrix(matriks_1d(shape[a], h[a], *bc[2*a:2*a+2]))
         for a in range(3)]
    return (sparse.kron(sparse.kron(T[0], I[1]), I[2])
            + sparse.kron(sparse.kron(I[0], T[1]), I[2])
            + sparse.kron(sparse.kron(I[0], I[1]), T[2])).tocsc()

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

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

def f(t, y, shape, h, bc, hitung):
    """u_t = lap u; hitung[0] mencatat semua panggilan."""
    hitung[0] += 1
    return lap3(y.reshape(shape), h, bc).ravel()

def belah(idx):
    """Nested dissection: dua belahan dulu, bidang pemisah terakhir."""
    if idx.size <= 27:
        return idx.ravel()
    v = np.moveaxis(idx, int(np.argmax(idx.shape)), 0)
    m = v.shape[0] // 2
    return np.concatenate([belah(v[:m]), belah(v[m + 1:]),
                           v[m].ravel()])

def awal(x, t):
    """Faktor satu sumbu dari solusi eksak (u = 0 di kedua ujung)."""
    return (np.sin(np.pi * x) * np.exp(-np.pi**2 * t)
            + 0.5 * np.sin(3 * np.pi * x) * np.exp(-9 * np.pi**2 * t))

# 1) Pola dan pewarnaan
geseran = [(s, axis) for axis in range(3) for s in (1, -1)]
bc = (("D", 0.0),) * 6
print("pola: sama dengan matriks?   warna SciPy   warna (i+2j+3k) mod 7")
for shape in ((6, 7, 8), (14, 14, 14)):
    A = matriks_3d(shape, (0.1, 0.1, 0.1), bc)
    P = pola_roll(shape, geseran, periodik=False)
    i, j, k = np.indices(shape)
    w = ((i + 2 * j + 3 * k) % 7).ravel()
    W = sparse.csr_matrix((np.ones(w.size), (np.arange(w.size), w)))
    print(f"  {str(shape):13s} {(A != 0).nnz == (P != 0).nnz}"
          f"              {group_columns(P).max() + 1:3d}"
          f"           7, sah: {(P @ W).max() == 1}")

# 2) Isi faktor LU untuk tiga urutan unknown
opsi = dict(diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
print("memori (MB): matriks A, lalu LU dengan tiga urutan")
print("   N   titik      A     COLAMD   MMD(A+A^T)   belah")
data = []
for N in (8, 12, 16, 20, 24, 28):
    A = matriks_3d((N, N, N), (1 / N,) * 3, bc)
    M = (sparse.eye(N**3) - 1e-3 * A).tocsc()
    p = belah(np.arange(N**3).reshape(N, N, N))
    isi = [N**3, M.nnz * 12e-6]
    for nama in ("COLAMD", "MMD_AT_PLUS_A", "belah"):
        if nama == "COLAMD" and N > 20:
            isi.append(np.nan)
            continue
        w0 = time.perf_counter()
        if nama == "COLAMD":
            lu = splu(M)
        elif nama == "belah":
            lu = splu(M[p][:, p].tocsc(), permc_spec="NATURAL", **opsi)
        else:
            lu = splu(M, permc_spec=nama, **opsi)
        isi.append(lu.nnz * 12e-6)
        print(f"waktu LU N={N} {nama}: {time.perf_counter() - w0:.2f} s",
              file=sys.stderr)
    teks = f"{isi[2]:7.1f}" if N <= 20 else "      -"
    print(f"  {N:2d}  {N**3:6d}  {isi[1]:6.2f}   {teks}   "
          f"{isi[3]:7.1f}    {isi[4]:7.1f}")
    data.append(isi)
data = np.array(data)
for kol, a, b, nama in ((2, 2, 3, "COLAMD"), (3, 4, 5, "MMD"),
                        (4, 4, 5, "belah")):
    q = np.log(data[b, kol] / data[a, kol]) / np.log(data[b, 0]
                                                     / data[a, 0])
    print(f"  pangkat terakhir {nama}: {q:.2f}")

# 3) BDF dibandingkan RK45: panggilan f dan galat
print("  N  t akhir  metode               galat     nfev  panggilan"
      "  LU")
for N, t_akhir in ((12, 0.1), (16, 0.1), (16, 1.0)):
    x, h = grid_sel(N, 0, 1)
    a, b = awal(x, 0.0), awal(x, t_akhir)
    u0 = (a[:, None, None] * a[:, None] * a).ravel()
    ref = (b[:, None, None] * b[:, None] * b).ravel()
    shape, hh = (N, N, N), (h, h, h)
    pilihan = {"RK45": {},
               "BDF, jac_sparsity": dict(jac_sparsity=pola_roll(
                   shape, geseran, periodik=False)),
               "BDF, jac = A": dict(jac=matriks_3d(shape, hh, bc))}
    for nama, o in pilihan.items():
        hitung, w0 = [0], time.perf_counter()
        sol = solve_ivp(f, (0, t_akhir), u0, method=nama.split(",")[0],
                        t_eval=[t_akhir], rtol=1e-5, atol=1e-8,
                        args=(shape, hh, bc, hitung), **o)
        print(f"waktu N={N} t={t_akhir} {nama}: "
              f"{time.perf_counter() - w0:.2f} s", file=sys.stderr)
        e = np.abs(sol.y[:, 0] - ref).max()
        print(f" {N:2d}   {t_akhir:4.1f}    {nama:18s} {e:.2e}   "
              f"{sol.nfev:5d}   {hitung[0]:5d}    {sol.nlu:2d}")

fig, ax = plt.subplots(figsize=(3.4, 2.3))
for kol, nama, w in ((1, r"$\mathbf{A}$", "k"),
                     (2, r"\texttt{COLAMD}", "C3"),
                     (3, r"\texttt{MMD\_AT\_PLUS\_A}", "C0"),
                     (4, r"\texttt{belah}", "C2")):
    ax.loglog(data[:, 0], data[:, kol], "o-", ms=3, color=w, label=nama)
ax.set(xlabel="banyaknya titik", ylabel="memori (MB)", ylim=(0.02, 1e3))
ax.legend(loc="upper left", ncols=2)
fig.savefig("../gambar/bab24_implisit.pdf")
