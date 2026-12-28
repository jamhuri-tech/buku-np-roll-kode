import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, y, dx):
    """sine-Gordon u_tt = u_xx - sin u, ujung terisolasi; y = [u, v]."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                  # cermin, u_x(0) = 0
    up[-1] = u[-2]                # cermin, u_x(L) = 0
    return np.concatenate([v, (up - 2 * u + um) / dx**2 - np.sin(u)])

def energi(u, v, dx):
    """e_h = sum w (v^2 / 2 + 1 - cos u) + sum (u_{j+1} - u_j)^2 / 2dx."""
    w = np.full(u.size, dx)
    w[[0, -1]] = dx / 2           # bobot trapesium (grid titik)
    return np.sum(w * (v**2 / 2 + 1 - np.cos(u))) \
        + np.sum(np.diff(u)**2) / (2 * dx)

def kink(x, t, nu, x0):
    """Kink 4 arctan(e^theta), theta = (x - x0 - nu t) / sqrt(1-nu^2)."""
    g = 1 / np.sqrt(1 - nu**2)
    theta = g * (x - x0 - nu * t)
    return 4 * np.arctan(np.exp(theta)), -2 * nu * g / np.cosh(theta)

def kink_antikink(x, t, nu, x0):
    """u = 4 arctan(sinh(g nu t) / (nu cosh(g (x - x0)))) dan u_t."""
    g = 1 / np.sqrt(1 - nu**2)
    a = np.sinh(g * nu * t) / (nu * np.cosh(g * (x - x0)))
    da = g * np.cosh(g * nu * t) / np.cosh(g * (x - x0))
    return 4 * np.arctan(a), 4 * da / (1 + a**2)

L, nu, x0 = 60.0, 0.5, 20.0
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12)
print("   N    dx    galat kink t = 20   orde   e_h awal   8 g_nu")
galat_lama = None
for N in (300, 600, 1200, 2400):
    dx = L / N
    x = np.arange(N + 1) * dx              # grid titik x_0, ..., x_N
    u0, v0 = kink(x, 0, nu, x0)
    sol = solve_ivp(f, (0, 20), np.concatenate([u0, v0]), args=(dx,),
                    **opsi)
    u, v = sol.y[:, -1].reshape(2, -1)
    galat = np.abs(u - kink(x, 20, nu, x0)[0]).max()
    orde = "  -  " if galat_lama is None else \
        f"{np.log2(galat_lama / galat):5.2f}"
    e0, e1 = energi(u0, v0, dx), energi(u, v, dx)
    print(f"{N:4d}  {dx:5.3f}     {galat:.3e}      {orde}   {e0:.6f}"
          f"   {8 / np.sqrt(1 - nu**2):.6f}")
    galat_lama = galat
print("e_h(20) = e_h(0) sampai 1e-12:", abs(e1 / e0 - 1) < 1e-12)

# Tabrakan kink-antikink: t dari -15 sampai 15, N = 1200
N = 1200
dx = L / N
x = np.arange(N + 1) * dx
t_eval = np.linspace(-15, 15, 301)
u0, v0 = kink_antikink(x, -15, nu, L / 2)
sol = solve_ivp(f, (-15, 15), np.concatenate([u0, v0]), args=(dx,),
                t_eval=t_eval, **opsi)
u = sol.y[:N + 1]
galat = np.abs(u[:, -1] - kink_antikink(x, 15, nu, L / 2)[0]).max()
print(f"kink-antikink: galat maks t = 15 = {galat:.2e}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
x_k = np.arange(601) * (L / 600)
u0, v0 = kink(x_k, 0, nu, x0)
sol_k = solve_ivp(f, (0, 20), np.concatenate([u0, v0]),
                  args=(L / 600,), t_eval=[0, 10, 20], **opsi)
for i, t in enumerate((0, 10, 20)):
    axs[0].plot(x_k[::6], sol_k.y[:601:6, i], "o", ms=1.2,
                color=f"C{i}")
    axs[0].plot(x_k, kink(x_k, t, nu, x0)[0], lw=0.6, color=f"C{i}",
                label=f"$t={t}$")
axs[0].set(xlabel="$x$", ylabel="$u$", xlim=(5, 45),
           yticks=[0, np.pi, 2 * np.pi], yticklabels=["0", r"$\pi$",
                                                       r"$2\pi$"])
axs[0].legend(loc="upper left")
gbr = axs[1].pcolormesh(x, t_eval, u.T, shading="auto", cmap="viridis",
                        rasterized=True)
fig.colorbar(gbr, ax=axs[1], label="$u$")
axs[1].set(xlabel="$x$", ylabel="$t$", xlim=(10, 50))
fig.savefig("../gambar/bab09_sine_gordon.pdf")
