import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp, cumulative_simpson
import matplotlib.pyplot as plt

def lap_n(u, dx):
    """u_xx grid sel dengan batas terisolasi (cermin sel)."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[0]                  # u_x(0) = 0
    up[-1] = u[-1]                # u_x(L) = 0
    return (up - 2 * u + um) / dx**2

def potensial_kimia(u, dx, eps):
    """mu = u^3 - u - eps^2 u_xx."""
    return u**3 - u - eps**2 * lap_n(u, dx)

def f(t, u, dx, eps):
    """Cahn--Hilliard u_t = mu_xx; tanpa flux u dan mu di kedua ujung."""
    return lap_n(potensial_kimia(u, dx, eps), dx)

def energi(u, dx, eps):
    """Energi bebas diskret: potensial per sel, gradien per sisi dalam."""
    d = np.diff(u) / dx
    return dx * np.sum(0.25 * (u**2 - 1)**2) + 0.5 * eps**2 * dx * d @ d

def disipasi(u, dx, eps):
    """-de_h/dt = dx sum ((mu_{j+1} - mu_j) / dx)^2 atas sisi dalam."""
    d = np.diff(potensial_kimia(u, dx, eps)) / dx
    return dx * d @ d

L, N, eps, rerata = 1.0, 200, 0.02, 0.2
dx = L / N
x = (np.arange(N) + 0.5) * dx
acak = np.random.default_rng(3).standard_normal(N)
u0 = rerata + 0.05 * (acak - acak.mean())
pola = sparse.diags([1, 1, 1, 1, 1], [-2, -1, 0, 1, 2], shape=(N, N))
sol = solve_ivp(f, (0, 1e3), u0, args=(dx, eps), method="BDF",
                jac_sparsity=pola, rtol=1e-8, atol=1e-10)
print(f"BDF: {sol.t.size - 1} langkah, nfev {sol.nfev}, njev {sol.njev}")
print(f"lambda terbesar ~ 16 eps^2/dx^4 = {16 * eps**2 / dx**4:.1e}")

massa = dx * sol.y.sum(axis=0)
e_h = np.array([energi(u, dx, eps) for u in sol.y.T])
q = np.array([disipasi(u, dx, eps) for u in sol.y.T])
neraca = e_h - e_h[0] + cumulative_simpson(q, x=sol.t, initial=0)
print(f"massa awal {massa[0]:.12f}, perubahan maks "
      f"{np.abs(massa - massa[0]).max():.1e}")
print(f"kenaikan e_h terbesar antar langkah: {np.diff(e_h).max():.1e}")
print(f"neraca e_h(t) - e_h(0) + int q dt: maks "
      f"{np.abs(neraca).max():.1e} (e_h(0) = {e_h[0]:.4f})")

u = sol.y[:, -1]
silang = np.flatnonzero(np.diff(np.sign(u)) != 0)
posisi = x[silang] - u[silang] * dx / (u[silang + 1] - u[silang])
n_muka = silang.size
per_muka = 2 * np.sqrt(2) * eps / 3
print(f"t = 1000: {n_muka} antarmuka di x =", np.round(posisi, 4))
print(f"e_h akhir {e_h[-1]:.6f}, n * 2 sqrt(2) eps / 3 = "
      f"{n_muka * per_muka:.6f}")
print(f"fraksi fase u > 0: {np.mean(u > 0):.3f}, aturan tuas "
      f"(1 + rerata)/2 = {(1 + rerata) / 2:.3f}")
j = silang[n_muka // 2]
dekat = np.abs(x - posisi[n_muka // 2]) < 0.1
tanda = np.sign(u[j + 1] - u[j])
profil = tanda * np.tanh((x - posisi[n_muka // 2]) / (np.sqrt(2) * eps))
print(f"profil antarmuka tengah vs tanh: galat maks "
      f"{np.abs(u[dekat] - profil[dekat]).max():.1e}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.3))
pc = axs[0].pcolormesh(x, sol.t[1:], sol.y[:, 1:].T, shading="auto",
                       cmap="RdBu_r", vmin=-1.1, vmax=1.1,
                       rasterized=True)
axs[0].set_yscale("log")
fig.colorbar(pc, ax=axs[0], label="$u$")
axs[0].set(xlabel="$x$", ylabel="$t$", ylim=(1e-6, 1e3))
axs[1].semilogx(sol.t[1:], e_h[1:])
for n_ in range(n_muka, 11):
    axs[1].axhline(n_ * per_muka, color="0.6", lw=0.5, ls="--")
axs[1].text(2e-6, 0.205, r"garis: $n\cdot2\sqrt{2}\,\varepsilon/3$")
axs[1].set(xlabel="$t$", ylabel="energi bebas $e_h$", xlim=(1e-6, 1e3))
fig.savefig("../gambar/bab10_cahn_hilliard.pdf")
