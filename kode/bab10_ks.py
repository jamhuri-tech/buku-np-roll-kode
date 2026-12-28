import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def uxxxx(u, dx):
    """Turunan keempat central difference orde 2, periodik."""
    return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u
            - 4 * np.roll(u, 1) + np.roll(u, 2)) / dx**4

def f(t, u, dx):
    """Kuramoto--Sivashinsky u_t = -(u^2/2)_x - u_xx - u_xxxx."""
    return -ux(0.5 * u**2, dx) - uxx(u, dx) - uxxxx(u, dx)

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

def laju_diskret(k, dx):
    """Laju tumbuh mode cos(k x) untuk sistem PDB yang dilinierkan."""
    s = np.sin(k * dx / 2)**2
    return 4 * s / dx**2 - 16 * s**2 / dx**4

L, N = 32 * np.pi, 256
dx = L / N
x = np.arange(N) * dx
geseran = [(1, 0), (-1, 0), (2, 0), (-2, 0)]
pola = pola_roll((N,), geseran)
opsi = dict(method="BDF", jac_sparsity=pola, rtol=1e-8, atol=1e-10)
print("laju tumbuh mode kecil 1e-6 cos(k x), t = 0..5:")
print("   n        k     terukur    diskret   kontinu k^2 - k^4")
for n in (4, 11, 16, 20):
    k = 2 * np.pi * n / L
    sol = solve_ivp(f, (0, 5), 1e-6 * np.cos(k * x), args=(dx,),
                    t_eval=[0, 5], **opsi)
    amp = np.abs(np.fft.rfft(sol.y, axis=0)[n])
    laju = np.log(amp[1] / amp[0]) / 5
    print(f"  {n:2d}   {k:.4f}   {laju:+.5f}   "
          f"{laju_diskret(k, dx):+.5f}   {k**2 - k**4:+.5f}")
print(f"lambda terbesar sistem PDB = {16 / dx**4 - 4 / dx**2:.0f}"
      f" (mode k dx = pi)")

u0 = np.cos(x / 16) * (1 + np.sin(x / 16))
print("pemilihan solver, t = 0..30:")
print("  metode          N = 128: nfev  njev  langkah"
      "   N = 256: nfev  njev  langkah")
for nama in ("RK45", "DOP853", "LSODA", "Radau", "BDF"):
    baris = f"  {nama:8s}"
    for n_ in (128, 256):
        h = L / n_
        xs = np.arange(n_) * h
        tambahan = {}
        if nama in ("BDF", "Radau"):
            tambahan["jac_sparsity"] = pola_roll((n_,), geseran)
        s = solve_ivp(f, (0, 30), np.cos(xs / 16) * (1 + np.sin(xs / 16)),
                      method=nama, args=(h,), rtol=1e-6, atol=1e-8,
                      **tambahan)
        baris += f"{s.nfev:16d} {s.njev:5d} {s.t.size - 1:8d}"
    print(baris)

t_eval = np.linspace(0, 150, 601)
sol = solve_ivp(f, (0, 150), u0, args=(dx,), t_eval=t_eval, **opsi)
gangguan = solve_ivp(f, (0, 150), u0 + 1e-6 * np.sin(3 * x / 16),
                     args=(dx,), t_eval=t_eval, **opsi)
x2 = np.arange(2 * N) * dx / 2
halus = solve_ivp(f, (0, 150), np.cos(x2 / 16) * (1 + np.sin(x2 / 16)),
                  args=(dx / 2,), t_eval=t_eval,
                  **dict(opsi, jac_sparsity=pola_roll((2 * N,), geseran)))
jarak = np.abs(gangguan.y - sol.y).max(axis=0)
jarak_grid = np.abs(halus.y[::2] - sol.y).max(axis=0)
pilih = (jarak > 1e-5) & (jarak < 1e-1)
lyap = np.polyfit(t_eval[pilih], np.log(jarak[pilih]), 1)[0]
rerata = np.abs(sol.y.mean(axis=0)).max()
print(f"rata-rata u, maks |mean|  : {rerata:.1e}")
print(f"laju pisah dua lintasan   : {lyap:.3f}")
print(f"jarak N=256 vs 512 > 0.1 sejak t = "
      f"{t_eval[np.argmax(jarak_grid > 0.1)]:.1f}")
print(f"BDF t = 0..150: nfev {sol.nfev}, njev {sol.njev}")

fig, ax = plt.subplots(figsize=(4.843, 2.6))
pc = ax.pcolormesh(x, t_eval, sol.y.T, shading="auto", cmap="RdBu_r",
                   rasterized=True)
fig.colorbar(pc, ax=ax, label="$u$")
ax.set(xlabel="$x$", ylabel="$t$")
fig.savefig("../gambar/bab10_ks.pdf")

fig, ax = plt.subplots(figsize=(4.843, 2.0))
ax.semilogy(t_eval, jarak, label=r"gangguan awal $10^{-6}$")
ax.semilogy(t_eval, jarak_grid, label="$N=256$ vs $N=512$")
ax.semilogy(t_eval, 2e-6 * np.exp(lyap * t_eval), "k:", lw=0.7,
            label=f"$e^{{{lyap:.3f}\\,t}}$")
ax.set(xlabel="$t$", ylabel=r"$\max_j|\Delta u_j|$", ylim=(1e-7, 10))
ax.legend(loc="lower right")
fig.savefig("../gambar/bab10_ks_pisah.pdf")
