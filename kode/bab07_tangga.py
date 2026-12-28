import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.special import erf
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

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D):
    """Ruas kanan sistem PDB: du/dt = D u_xx."""
    return D * uxx(u, dx)

def eksak(x, t, D, a, b, L):
    """Kotak 1 di a < x < b: selisih dua erf, ditambah bayangan."""
    s = np.sqrt(4 * D * t)
    u = 0.0
    for n in (-1, 0, 1):                    # bayangan periodik
        u = u + 0.5 * (erf((x - a + n * L) / s)
                       - erf((x - b + n * L) / s))
    return u

def tangga(x, a, b, tengah):
    """Kondisi awal kotak; nilai di titik loncatan = tengah."""
    u = np.where((x > a) & (x < b), 1.0, 0.0)
    u[np.isclose(x, a) | np.isclose(x, b)] = tengah
    return u

L, D, a, b = 20.0, 0.1, 8.0, 12.0
N = 200
dx = L / N
x = np.arange(N) * dx
pola = pola_roll((N,), [(1, 0), (-1, 0)])
t_eval = [0.0, 0.1, 1.0, 10.0]
sol = solve_ivp(f, (0, 10), tangga(x, a, b, 0.5), method="BDF",
                t_eval=t_eval, rtol=1e-8, atol=1e-10,
                jac_sparsity=pola, args=(dx, D))
print("  t     galat maks   massa")
for k, t in enumerate(sol.t[1:], 1):
    g = np.abs(sol.y[:, k] - eksak(x, t, D, a, b, L)).max()
    print(f"{t:5.1f}   {g:.3e}   {dx * sol.y[:, k].sum():.12f}")
print(f"nfev {sol.nfev}, njev {sol.njev}, nlu {sol.nlu}")

print("uji orde pada t = 1 (nilai di loncatan 0.5 dan 1.0):")
daftar_N = [100, 200, 400, 800]
galat = {0.5: [], 1.0: []}
for Nk in daftar_N:
    dxk = L / Nk
    xk = np.arange(Nk) * dxk
    for tengah in (0.5, 1.0):
        s = solve_ivp(f, (0, 1), tangga(xk, a, b, tengah),
                      method="BDF", rtol=1e-11, atol=1e-13,
                      jac_sparsity=pola_roll((Nk,), [(1, 0), (-1, 0)]),
                      args=(dxk, D))
        galat[tengah].append(
            np.abs(s.y[:, -1] - eksak(xk, 1.0, D, a, b, L)).max())
    print(f"  N = {Nk:3d}: {galat[0.5][-1]:.3e}   {galat[1.0][-1]:.3e}")
for tengah, g in galat.items():
    orde = np.log2(np.array(g[:-1]) / np.array(g[1:]))
    print(f"  orde (tengah = {tengah}):", np.round(orde, 2))

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.3, 1])
xh = np.linspace(0, L, 1000)
for k, t in enumerate(sol.t):
    ax1.plot(x, sol.y[:, k], label=f"$t={t:g}$")
    if t > 0:
        ax1.plot(xh, eksak(xh, t, D, a, b, L), "k:", lw=0.8)
ax1.set(xlabel="$x$", ylabel="$u$", xlim=(4, 16))
ax1.legend(loc="upper left", fontsize=7)
for tengah, g in galat.items():
    ax2.loglog(daftar_N, g, "o-", ms=3, label=f"nilai loncatan {tengah}")
Nr = np.array(daftar_N)
ax2.loglog(Nr, 0.5 * galat[0.5][0] * (Nr[0] / Nr)**2, "k:", lw=0.8,
           label="orde 2")
ax2.loglog(Nr, 0.5 * galat[1.0][0] * (Nr[0] / Nr), "k--", lw=0.8,
           label="orde 1")
ax2.set_xticks(daftar_N, [f"{n}" for n in daftar_N])
ax2.minorticks_off()
ax2.set(xlabel="$N$", ylabel="galat maks pada $t=1$", ylim=(1e-5, 5))
ax2.legend(fontsize=7, loc="upper right")
fig.savefig("../gambar/bab07_tangga.pdf")
