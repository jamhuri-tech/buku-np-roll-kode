import gc
import sys
import time
import tracemalloc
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

def mode(x, y, z, L):
    """Mode awal: u = 0 di sisi x, terisolasi di sisi y, z periodik."""
    return (np.sin(np.pi * x / L[0])[:, None, None]
            * np.cos(np.pi * y / L[1])[:, None]
            * np.cos(2 * np.pi * z / L[2]))

# 1) Persiapan
L, D, t_akhir = (1.0, 1.5, 2.0), 1.0, 0.05
bc = (("D", 0.0), ("D", 0.0), ("N", 0.0), ("N", 0.0), None, None)
kappa = np.pi * np.array([1 / L[0], 1 / L[1], 2 / L[2]])
mu = D * (kappa**2).sum()
print(f"laju peluruhan eksak mu = {mu:.6f}")

# 2) Galat dan nfev; ramalan galat dari laju diskret
print("  N      titik   galat maks   ramalan     orde   nfev  "
      "nfev / N^2")
data = []
for N in (8, 16, 24, 32, 40):
    n = (N, 3 * N // 2, 2 * N)
    (x, hx), (y, hy), (z, hz) = [grid_sel(n[a], 0, L[a])
                                 for a in range(3)]
    h = np.array([hx, hy, hz])
    u0 = mode(x, y, z, L)
    w0 = time.perf_counter()
    sol = solve_ivp(f, (0, t_akhir), u0.ravel(), method="RK45",
                    t_eval=[t_akhir], rtol=1e-7, atol=1e-10,
                    args=(n, h, D, bc))
    print(f"waktu N={N}: {time.perf_counter() - w0:.2f} s",
          file=sys.stderr)
    e = np.abs(sol.y[:, 0] - u0.ravel() * np.exp(-mu * t_akhir)).max()
    mu_h = D * (4 / h**2 * np.sin(kappa * h / 2)**2).sum()
    ramal = np.abs(u0).max() * abs(np.exp(-mu_h * t_akhir)
                                   - np.exp(-mu * t_akhir))
    orde = "  -  " if not data else \
        f"{np.log(data[-1][1] / e) / np.log(N / data[-1][0]):5.2f}"
    print(f"{N:3d}  {u0.size:9d}   {e:.3e}    {ramal:.3e}  {orde}  "
          f"{sol.nfev:5d}  {sol.nfev / N**2:6.3f}")
    data.append([N, e, sol.nfev])

# 3) Memori puncak solve_ivp, dalam satuan ukuran u (N = 16)
n = (16, 24, 32)
(x, hx), (y, hy), (z, hz) = [grid_sel(n[a], 0, L[a]) for a in range(3)]
u0 = mode(x, y, z, L)
print("memori puncak solve_ivp / ukuran u, N = 16")
for nama, t_eval in (("t_eval=[t_akhir]", [t_akhir]),
                     ("t_eval 200 waktu", np.linspace(0, t_akhir, 200)),
                     ("tanpa t_eval", None)):
    gc.collect()
    tracemalloc.start()
    sol = solve_ivp(f, (0, t_akhir), u0.ravel(), t_eval=t_eval,
                    rtol=1e-7, atol=1e-10, args=(n, (hx, hy, hz), D, bc))
    puncak = tracemalloc.get_traced_memory()[1] / u0.nbytes
    tracemalloc.stop()
    print(f"  {nama:17s} {puncak:6.0f}   (langkah {sol.t.size:3d})"
          if t_eval is None else f"  {nama:17s} {puncak:6.0f}")

# 4) Potongan waktu: simpan irisan y pertama saja
def simpan_irisan(u0, t_simpan, ambil, args, bersih=True):
    """solve_ivp per potongan waktu; hanya ambil(u) yang disimpan."""
    u, hasil = u0.ravel(), [ambil(u0)]
    langkah = None
    for a, b in zip(t_simpan[:-1], t_simpan[1:]):
        sol = solve_ivp(f, (a, b), u, t_eval=[b], rtol=1e-7, atol=1e-10,
                        first_step=langkah, args=args)
        u = sol.y[:, -1].copy()
        langkah = min(0.25 * min(args[1])**2 / D, b - a)
        hasil.append(ambil(u.reshape(u0.shape)))
        if bersih:                            # buang sisa solve_ivp
            del sol
            gc.collect()
    return np.array(hasil)

t_simpan = np.linspace(0, t_akhir, 6)
for bersih in (False, True):
    gc.collect()
    tracemalloc.start()
    film = simpan_irisan(u0, t_simpan, lambda u: u[:, 0, :].copy(),
                         (n, (hx, hy, hz), D, bc), bersih)
    puncak = tracemalloc.get_traced_memory()[1] / u0.nbytes
    tracemalloc.stop()
    nama = "+ gc.collect" if bersih else "per potongan"
    print(f"  {nama:17s} {puncak:6.0f}   (irisan {film.shape})")

data = np.array(data)
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.0),
                       width_ratios=(1, 1, 1.15))
N = data[:, 0]
ax[0].loglog(N, data[:, 1], "o-", ms=3)
ax[0].loglog(N, data[0, 1] * (N[0] / N)**2, "k:", label="orde 2")
ax[1].loglog(N, data[:, 2], "o-", ms=3, color="C3")
ax[1].loglog(N, data[-1, 2] * (N / N[-1])**2, "k:", label="$N^2$")
for a, judul in zip(ax, ("galat maks", "\\texttt{nfev}")):
    a.set(xlabel="$N$", title=judul)
    a.set_xticks(N, [f"{int(q)}" for q in N])
    a.minorticks_off()
    a.legend()
c = ax[2].pcolormesh(x, z, film[-1].T, cmap="RdBu_r", vmin=-0.5,
                     vmax=0.5, shading="nearest", rasterized=True)
ax[2].set(xlabel="$x$", ylabel="$z$", title="$u$ di irisan $y=h/2$")
fig.colorbar(c, ax=ax[2])
fig.savefig("../gambar/bab24_panas.pdf")
