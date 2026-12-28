import cProfile
import pstats
import sys
import time
import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def laplace(u, h):
    """Laplacian n dimensi, u = 0 di semua sisi, grid sel."""
    d = np.zeros_like(u)
    for a in range(u.ndim):
        um, up = np.roll(u, 1, axis=a), np.roll(u, -1, axis=a)
        w = np.moveaxis(u, a, 0)
        np.moveaxis(um, a, 0)[0] = -w[0]
        np.moveaxis(up, a, 0)[-1] = -w[-1]
        d += (um - 2 * u + up) / h**2
    return d

def f(t, y, shape, h):
    """u_t = lap u + 20 u (1 - u)."""
    u = y.reshape(shape)
    return (laplace(u, h) + 20 * u * (1 - u)).ravel()

def f_loop(t, y, shape, h):
    """Sama dengan f di 2D, ditulis titik demi titik."""
    n, m = shape
    u, d = y.reshape(shape), np.empty(shape)
    for i in range(n):
        for j in range(m):
            w = u[i - 1, j] if i > 0 else -u[i, j]
            e = u[i + 1, j] if i < n - 1 else -u[i, j]
            s = u[i, j - 1] if j > 0 else -u[i, j]
            a = u[i, j + 1] if j < m - 1 else -u[i, j]
            d[i, j] = ((w + e + s + a - 4 * u[i, j]) / h**2
                       + 20 * u[i, j] * (1 - u[i, j]))
    return d.ravel()

def pola(shape):
    """Pola Jacobian: titik itu sendiri dan tetangga dekatnya."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    kolom = [idx.ravel()] + [np.roll(idx, g, axis=a).ravel()
                             for a in range(len(shape)) for g in (1, -1)]
    n = idx.size
    return sparse.csr_matrix(
        (np.ones(n * len(kolom)), (np.tile(np.arange(n), len(kolom)),
                                   np.concatenate(kolom))), shape=(n, n))

def awal(shape):
    """Gundukan halus yang nol di semua sisi."""
    x = [np.sin(np.pi * (np.arange(n) + 0.5) / n) for n in shape]
    return 0.1 * np.prod(np.meshgrid(*x, indexing="ij"), axis=0).ravel()

def profil(fun, shape, t_akhir, **opsi):
    """Jalankan solve_ivp di bawah cProfile."""
    p = cProfile.Profile()
    p.enable()
    sol = solve_ivp(fun, (0, t_akhir), awal(shape), t_eval=[t_akhir],
                    args=(shape, 1 / shape[0]), **opsi)
    p.disable()
    return pstats.Stats(p).stats, sol

def jumlah(stats, nama, kolom):
    """Jumlah satu kolom statistik untuk fungsi bernama sama.

    Kolom: 0 banyaknya panggilan, 2 waktu sendiri, 3 waktu kumulatif.
    """
    return sum(isi[kolom] for kunci, isi in stats.items()
               if kunci[2] == nama)

kasus = {
    "RK45, $16^3$": (f, (16,) * 3, 0.1, {}),
    "RK45, $64^3$": (f, (64,) * 3, 0.004, {}),
    "BDF, $96^2$": (f, (96,) * 2, 0.1,
                    dict(method="BDF", jac_sparsity=pola((96, 96)))),
    "RK45, loop, $16^2$": (f_loop, (16,) * 2, 0.02, {})}
bagian = {}
print("kasus                 nfev  panggilan f  np.roll")
for nama, (fun, shape, t_akhir, opsi) in kasus.items():
    st, sol = profil(fun, shape, t_akhir, **opsi)
    inti = fun.__name__
    total = jumlah(st, "solve_ivp", 3)
    geser, semua = jumlah(st, "roll", 3), jumlah(st, inti, 3)
    aljabar = (jumlah(st, "splu", 3)
               + jumlah(st, "<method 'solve' of 'SuperLU' objects>", 2))
    if fun is f:
        tepi = jumlah(st, "moveaxis", 3)
        hitung = semua - geser - tepi
    else:
        tepi, hitung = 0.0, semua
    bagian[nama] = np.array([geser, tepi, hitung, aljabar,
                             total - semua - aljabar]) / total
    print(f"{nama.replace('$', ''):20s} {sol.nfev:5d}"
          f"  {jumlah(st, inti, 0):8d}  {jumlah(st, 'roll', 0):8d}")
    w0 = time.perf_counter()
    solve_ivp(fun, (0, t_akhir), awal(shape), t_eval=[t_akhir],
              args=(shape, 1 / shape[0]), **opsi)
    polos = time.perf_counter() - w0
    print(f"{nama:20s} total {total:6.2f} s, tanpa profiler {polos:6.2f}"
          " s; persen:", *[f"{100 * q:5.1f}" for q in bagian[nama]],
          file=sys.stderr)

# Harga satu evaluasi: loop Python melawan np.roll
u, arg = awal((64, 64)), ((64, 64), 1 / 64)
for fun, ulang in ((f_loop, 10), (f, 2000)):
    waktu = []
    for _ in range(ulang):
        w0 = time.perf_counter()
        fun(0.0, u, *arg)
        waktu.append(time.perf_counter() - w0)
    print(f"{fun.__name__:7s} 64 x 64: {np.median(waktu) * 1e6:8.1f} us",
          file=sys.stderr)
print(f"selisih f_loop dan f: "
      f"{np.abs(f_loop(0, u, *arg) - f(0, u, *arg)).max():.0e}")

# Gambar
fig, ax = plt.subplots(figsize=(4.843, 1.9))
kiri = np.zeros(len(kasus))
label = (r"\texttt{np.roll}", "koreksi tepi", r"aritmetika di \texttt{f}",
         "LU dan substitusi", "integrator")
warna = ("#4477AA", "#66CCEE", "#CCBB44", "#EE6677", "#BBBBBB")
for m in range(5):
    q = np.array([bagian[nama][m] for nama in kasus]) * 100
    ax.barh(list(kasus), q, left=kiri, color=warna[m], height=0.6,
            label=label[m], edgecolor="white", linewidth=0.6)
    kiri += q
ax.invert_yaxis()
ax.set(xlabel="persen waktu", xlim=(0, 100))
ax.tick_params(axis="y", length=0)
fig.legend(loc="outside upper center", ncols=5, fontsize=7,
           handlelength=1, columnspacing=1)
fig.savefig("../gambar/bab26_profil.pdf")
