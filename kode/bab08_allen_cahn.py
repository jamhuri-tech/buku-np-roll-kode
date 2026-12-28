import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, eps):
    """Allen-Cahn u_t = eps^2 u_xx + u - u^3, periodik."""
    return eps**2 * uxx(u, dx) + u - u**3

def energi(u, dx, eps):
    """e_h = sum dx [eps^2/2 ((u_{j+1} - u_j)/dx)^2 + (1 - u^2)^2/4]."""
    gx = (np.roll(u, -1) - u) / dx
    return dx * np.sum(0.5 * eps**2 * gx**2 + 0.25 * (1 - u**2)**2)

def antarmuka(u):
    """Banyaknya pergantian tanda u (antarmuka) pada grid periodik."""
    return int(np.sum(np.sign(u) != np.sign(np.roll(u, -1))))

# Grid periodik x_j = j dx, j = 0, ..., N-1, pada 0 <= x < 1
L, N, eps = 1.0, 256, 0.025
dx = L / N
x = np.arange(N) * dx
pola = sparse.diags([1, 1, 1, 1, 1], [-N + 1, -1, 0, 1, N - 1],
                    shape=(N, N))
opsi = dict(method="BDF", jac_sparsity=pola, rtol=1e-8, atol=1e-10)

# 1) Profil kink tanh((x - x0) / (sqrt(2) eps)): tunak
w = np.sqrt(2) * eps
u0 = np.tanh((x - 0.25) / w) * np.tanh((0.75 - x) / w)
s = solve_ivp(f, (0, 20), u0, args=(dx, eps), **opsi)
print(f"pasangan kink, t = 20: maks |u - u0| = "
      f"{np.abs(s.y[:, -1] - u0).max():.2e}")

# 2) Gangguan acak kecil: pembentukan domain dan penggabungan
rng = np.random.default_rng(8)
u0 = 0.05 * rng.standard_normal(N)
t_g = np.concatenate([[0], np.geomspace(0.1, 2000, 120)])
sol = solve_ivp(f, (0, 2000), u0, t_eval=t_g, args=(dx, eps), **opsi)
e_h = np.array([energi(u, dx, eps) for u in sol.y.T])
de = np.diff(e_h)
print(f"nfev {sol.nfev}, njev {sol.njev}")
print(f"energi turun monoton: {bool(np.all(de <= 1e-12))}, "
      f"kenaikan terbesar {de.max():.1e}")
print("     t    antarmuka   energi")
for t in (0, 1, 5, 20, 100, 500, 2000):
    k = np.argmin(np.abs(sol.t - t))
    print(f"  {sol.t[k]:6.1f}    {antarmuka(sol.y[:, k]):3d}     "
          f"{e_h[k]:.5f}")
e_kink = 2 * np.sqrt(2) / 3 * eps
print(f"energi satu antarmuka 2 sqrt(2) eps / 3 = {e_kink:.5f}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.5, 1])
cm = ax1.pcolormesh(x, np.log10(sol.t[1:]), sol.y[:, 1:].T,
                    cmap="RdBu_r", vmin=-1, vmax=1, rasterized=True)
ax1.set(xlabel="$x$", ylabel="$\\log_{10} t$")
fig.colorbar(cm, ax=ax1, label="$u$", ticks=[-1, 0, 1])
ax2.loglog(sol.t[1:], e_h[1:], label="$e_h(t)$")
n_a = np.array([antarmuka(u) for u in sol.y.T])
ax2.loglog(sol.t[t_g >= 5], n_a[t_g >= 5] * e_kink, "--",
           label="antarmuka $\\times\\,2\\sqrt{2}\\varepsilon/3$")
ax2.set(xlabel="$t$", ylabel="energi")
ax2.legend(fontsize=7, loc="lower left")
fig.savefig("../gambar/bab08_allen_cahn.pdf")
