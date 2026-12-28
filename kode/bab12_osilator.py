import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx_d(u, dx):
    """u_xx titik dalam x_1..x_{N-1}, Dirichlet u = 0 di kedua ujung."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0                       # g0 = 0
    up[-1] = 0.0                      # gL = 0
    return (up - 2 * u + um) / dx**2

def f(t, u, dx, v):
    """du/dt = -i (-u_xx / 2 + v u)."""
    return -1j * (-0.5 * uxx_d(u, dx) + v * u)

def energi(u, dx, v):
    """Energi diskret; u_0 = u_N = 0 ikut dalam beda maju."""
    d = np.diff(np.concatenate([[0], u, [0]])) / dx
    return dx * (0.5 * np.sum(np.abs(d)**2) + np.sum(v * np.abs(u)**2))

def koheren(x, t, a):
    """Keadaan koheren osilator v = x^2 / 2 dengan pusat awal a."""
    fase = -a * x * np.sin(t) + 0.25 * a**2 * np.sin(2 * t) - 0.5 * t
    return np.pi**-0.25 * np.exp(-0.5 * (x - a * np.cos(t))**2
                                 + 1j * fase)

L, a, t_akhir = 20.0, 3.0, 4 * np.pi
print(f"keadaan koheren, a = {a}, galat maks di t = 4 pi (dua periode)")
galat_lama = None
for N in (100, 200, 400, 800):
    dx = L / N
    x = -L / 2 + np.arange(1, N) * dx     # titik dalam
    v = 0.5 * x**2
    sol = solve_ivp(f, (0, t_akhir), koheren(x, 0, a), method="DOP853",
                    args=(dx, v), rtol=1e-10, atol=1e-12)
    galat = np.abs(sol.y[:, -1] - koheren(x, t_akhir, a)).max()
    orde = "" if galat_lama is None else \
        f"orde {np.log2(galat_lama / galat):.2f}"
    print(f"  N = {N:3d}: galat {galat:.2e}  nfev {sol.nfev:6d}  {orde}")
    galat_lama = galat

N = 400
dx = L / N
x = -L / 2 + np.arange(1, N) * dx
v = 0.5 * x**2
t_eval = np.linspace(0, t_akhir, 401)
sol = solve_ivp(f, (0, t_akhir), koheren(x, 0, a), method="DOP853",
                args=(dx, v), rtol=1e-10, atol=1e-12, t_eval=t_eval)
rho = np.abs(sol.y)**2
pusat = dx * x @ rho
e = [energi(u, dx, v) for u in sol.y.T]
print(f"N = 400: max |<x> - a cos t| = "
      f"{np.abs(pusat - a * np.cos(t_eval)).max():.2e}")
print(f"  energi awal {e[0]:.8f}, teori (1 + a^2) / 2 = "
      f"{0.5 * (1 + a**2):.8f}")
print(f"  energi: max |de| = {np.ptp(e):.1e}")
print(f"  norma: max |dnorma| = {np.ptp(dx * rho.sum(axis=0)):.1e}")
print(f"  |u| di batas x = +-10: {np.abs(sol.y[[0, -1]]).max():.1e}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
axs[0].pcolormesh(x, t_eval, rho.T, shading="auto", rasterized=True)
axs[0].plot(a * np.cos(t_eval), t_eval, "w--", lw=0.6)
axs[0].set(xlabel="$x$", ylabel="$t$", xlim=(-6, 6))
i = np.searchsorted(t_eval, 0.5 * np.pi)
axs[1].plot(x, sol.y[:, i].real, lw=0.6, label="$\\mathrm{Re}\\,u$")
axs[1].plot(x, np.abs(sol.y[:, i]), "k", label="$|u|$")
axs[1].plot(x, v / 10, color="0.6", lw=0.6, ls=":", label="$v/10$")
axs[1].set(xlabel="$x$", xlim=(-6, 6), ylim=(-0.9, 1.1))
axs[1].legend(loc="upper right")
fig.savefig("../gambar/bab12_osilator.pdf")
