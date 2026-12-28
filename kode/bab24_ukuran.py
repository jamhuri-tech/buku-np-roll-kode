import sys
import time
import numpy as np
from scipy.integrate import solve_ivp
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

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def f(t, y, shape, h, D, bc):
    """u_t = D lap u di dalam balok."""
    return D * lap3(y.reshape(shape), h, bc).ravel()

def ramal_nfev(N, D, t_akhir):
    """nfev RK45 untuk kubus satuan: 6 evaluasi per langkah 3.31 / rho."""
    return 6 * 12 * N**2 * D * t_akhir / 3.31

# 1) Uji ramalan pada kubus u = 0 di semua sisi
bc, w_titik = (("D", 0.0),) * 6, 15e-9            # detik per titik
print("uji ramalan nfev, D = 1")
print("   N   t akhir   ramalan   nfev   rasio")
for N, t_akhir in ((16, 0.1), (32, 0.05), (64, 0.01)):
    x, h = grid_sel(N, 0, 1)
    s = np.sin(np.pi * x)
    u0 = s[:, None, None] * s[:, None] * s
    w0 = time.perf_counter()
    sol = solve_ivp(f, (0, t_akhir), u0.ravel(), t_eval=[t_akhir],
                    rtol=1e-6, atol=1e-8,
                    args=(u0.shape, (h, h, h), 1.0, bc))
    w = time.perf_counter() - w0
    n = ramal_nfev(N, 1.0, t_akhir)
    print(f"  {N:3d}   {t_akhir:5.2f}   {n:8.0f}  {sol.nfev:5d}   "
          f"{sol.nfev / n:5.2f}")
    print(f"waktu N={N}: {w:.2f} s, "
          f"{w / sol.nfev / N**3 * 1e9:.1f} ns/titik/evaluasi",
          file=sys.stderr)

# 2) Perkiraan sampai t = 0.1 (15 ns per titik per evaluasi)
print("perkiraan RK45 sampai D t = 0.1 dan LU")
print("   N       titik    u (MB)   RK45 (GB)      nfev    waktu"
      "        LU (GB)")
tabel = []
for N in (16, 32, 64, 128, 256, 512):
    n = N**3
    nfev = 1.2 * ramal_nfev(N, 1.0, 0.1)
    detik = nfev * n * w_titik
    teks = f"{detik:6.1f} s  " if detik < 60 else \
        f"{detik / 60:6.1f} mnt" if detik < 3600 else \
        f"{detik / 3600:6.1f} jam" if detik < 86400 else \
        f"{detik / 86400:6.1f} hr "
    lu = 46.5e-3 * (n / 8000)**1.6                # dari contoh berikut
    print(f" {N:3d}  {n:10d}   {n * 8e-6:7.2f}   {20 * n * 8e-9:8.3f}  "
          f"{nfev:8.0f}   {teks}  {lu:10.3g}")
    tabel.append([N, n * 8e-9, 20 * n * 8e-9, lu, detik])

a = np.array(tabel)
fig, ax = plt.subplots(1, 2, figsize=(4.843, 2.2))
for kol, nama, w in ((1, "array $u$", "C0"), (2, r"\texttt{RK45}", "k"),
                     (3, "LU", "C3")):
    ax[0].loglog(a[:, 0], a[:, kol], "o-", ms=3, color=w, label=nama)
ax[0].axhline(8, color="0.6", lw=0.6, ls="--")
ax[0].text(300, 10, "8 GB", va="bottom")
ax[0].set(xlabel="$N$", title="memori (GB)", ylim=(1e-5, 1e6))
ax[0].legend(loc="upper left")
ax[1].loglog(a[:, 0], a[:, 4], "o-", ms=3, color="k")
for q, nama in ((60, "1 menit"), (3600, "1 jam"), (86400, "1 hari")):
    ax[1].axhline(q, color="0.6", lw=0.6, ls="--")
    ax[1].text(15, q * 1.2, nama, va="bottom")
ax[1].set(xlabel="$N$", title=r"waktu \texttt{RK45} (detik)")
for b in ax:
    b.set_xticks(a[:, 0], [f"{int(q)}" for q in a[:, 0]])
    b.minorticks_off()
fig.savefig("../gambar/bab24_ukuran.pdf")
