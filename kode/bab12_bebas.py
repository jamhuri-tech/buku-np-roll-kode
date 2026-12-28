import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def hamilton(u, dx, v):
    """Operator h u = -u_xx / 2 + v u (v array real per titik)."""
    return -0.5 * uxx(u, dx) + v * u

def f(t, u, dx, v):
    """Schrodinger i u_t = h u, jadi du/dt = -i h u (u kompleks)."""
    return -1j * hamilton(u, dx, v)

def norma(u, dx):
    """Norma diskret dx sum |u_j|^2."""
    return dx * np.sum(np.abs(u)**2)

def energi(u, dx, v):
    """Energi diskret: beda maju untuk u_x, ditambah v |u|^2."""
    d = (np.roll(u, -1) - u) / dx
    return dx * np.sum(0.5 * np.abs(d)**2 + v * np.abs(u)**2)

def eksak(x, t, x0, k0, sig):
    """Paket Gauss bebas untuk i u_t = -u_xx / 2 di garis tak hingga."""
    s = sig**2 + 1j * t
    return ((np.pi * sig**2)**-0.25 * np.sqrt(sig**2 / s)
            * np.exp(1j * (k0 * x - 0.5 * k0**2 * t))
            * np.exp(-(x - x0 - k0 * t)**2 / (2 * s)))

L, x0, k0, sig, t_akhir = 60.0, 20.0, 2.0, 1.0, 4.0
print("paket bebas, DOP853 rtol 1e-10: galat maks di t = 4")
galat_lama = None
for N in (300, 600, 1200, 2400):
    dx = L / N
    x = np.arange(N) * dx
    v = np.zeros(N)
    u0 = eksak(x, 0, x0, k0, sig)
    sol = solve_ivp(f, (0, t_akhir), u0, method="DOP853", args=(dx, v),
                    rtol=1e-10, atol=1e-12)
    galat = np.abs(sol.y[:, -1] - eksak(x, t_akhir, x0, k0, sig)).max()
    orde = "" if galat_lama is None else \
        f"orde {np.log2(galat_lama / galat):.2f}"
    print(f"  N = {N:4d}: galat {galat:.2e}  nfev {sol.nfev:6d}  {orde}")
    galat_lama = galat
print("  dtype y0:", u0.dtype, "  dtype sol.y:", sol.y.dtype)

N = 600
dx = L / N
x = np.arange(N) * dx
v = np.zeros(N)
u0 = eksak(x, 0, x0, k0, sig)
n0, e0 = norma(u0, dx), energi(u0, dx, v)
print(f"N = 600: norma awal {n0:.12f}")
print(f"  energi awal {e0:.6f} (kontinu "
      f"{0.5 * (k0**2 + 0.5 / sig**2):.6f})")
print("rtol      nfev   |dnorma|   |denergi|  galat(t = 4)")
for rtol in (1e-4, 1e-6, 1e-8, 1e-10):
    sol = solve_ivp(f, (0, t_akhir), u0, method="DOP853", args=(dx, v),
                    rtol=rtol, atol=rtol * 1e-2)
    u = sol.y[:, -1]
    print(f"{rtol:.0e}  {sol.nfev:6d}   {abs(norma(u, dx) - n0):.1e}"
          f"    {abs(energi(u, dx, v) - e0):.1e}    "
          f"{np.abs(u - eksak(x, t_akhir, x0, k0, sig)).max():.2e}")

t_eval = np.linspace(0, t_akhir, 201)
sol = solve_ivp(f, (0, t_akhir), u0, method="DOP853", args=(dx, v),
                rtol=1e-10, atol=1e-12, t_eval=t_eval)
lebar = [np.sqrt(dx * np.sum((x - x0 - k0 * t)**2 * np.abs(u)**2))
         for u, t in zip(sol.y.T, sol.t)]
tc = t_akhir * np.cos(k0 * dx)       # dispersi diskret
print(f"lebar di t = 4: {lebar[-1]:.6f}, kontinu "
      f"{np.sqrt(0.5 * (sig**2 + t_akhir**2 / sig**2)):.6f}, diskret "
      f"{np.sqrt(0.5 * (sig**2 + tc**2 / sig**2)):.6f}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
for k, t in enumerate((0, 2, 4)):
    i = np.searchsorted(t_eval, t)
    axs[0].plot(x, np.abs(sol.y[:, i])**2, color=f"C{k}",
                label=f"$t={t}$")
    axs[0].plot(x, np.abs(eksak(x, t, x0, k0, sig))**2, "k--", lw=0.5)
axs[0].plot(x, sol.y[:, -1].real, color="C2", lw=0.3,
            label="$\\mathrm{Re}\\,u$, $t=4$")
axs[0].set(xlabel="$x$", ylabel="$|u|^2$", xlim=(10, 45))
axs[0].legend()
axs[1].plot(sol.t, lebar, label="numerik")
axs[1].plot(sol.t, np.sqrt(0.5 * (sig**2 + sol.t**2 / sig**2)), "k--",
            lw=0.8, label="teori")
axs[1].set(xlabel="$t$", ylabel="lebar $s(t)$")
axs[1].legend()
fig.savefig("../gambar/bab12_bebas.pdf")
