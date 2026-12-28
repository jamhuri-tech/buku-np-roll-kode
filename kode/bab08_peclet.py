import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, u, dx, c, D, skema):
    """u_t = -c u_x + D u_xx, Dirichlet u(0) = 0, u(1) = 1, c > 0."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0                   # g0
    up[-1] = 1.0                  # gL
    if skema == "sentral":
        dudx = (up - um) / (2 * dx)
    else:                         # upwind: c > 0, beda mundur
        dudx = (u - um) / dx
    return -c * dudx + D * (up - 2 * u + um) / dx**2

def u_tunak(x, c, D):
    """Solusi tunak eksak (exp(c x / D) - 1) / (exp(c / D) - 1)."""
    return np.expm1(c * x / D) / np.expm1(c / D)

def rho(pe, skema):
    """Akar persamaan beda tunak: u_j = (rho^j - 1) / (rho^N - 1)."""
    if skema == "sentral":
        return (1 + pe / 2) / (1 - pe / 2)
    return 1 + pe

# Hanya titik dalam x_1, ..., x_{N-1} yang kita simpan (Dirichlet)
c, D = 1.0, 0.02                  # Pe global c L / D = 50
opsi = dict(method="BDF", rtol=1e-10, atol=1e-12)
profil = {}
print("  N    Pe  skema      rho     min u   galat maks  vs diskret")
for N in (10, 20, 40, 80, 160):
    dx = 1.0 / N
    x = np.arange(1, N) * dx
    pe = c * dx / D
    for skema in ("sentral", "upwind"):
        sol = solve_ivp(f, (0, 20), x.copy(), args=(dx, c, D, skema),
                        **opsi)
        u = sol.y[:, -1]
        r = rho(pe, skema)
        u_d = (r**np.arange(1, N) - 1) / (r**N - 1)
        g = np.abs(u - u_tunak(x, c, D)).max()
        print(f"{N:4d} {pe:5.2f}  {skema:8s} {r:7.3f} {u.min():+.4f}"
              f"   {g:.3e}  {np.abs(u - u_d).max():.1e}")
        profil[N, skema] = (x, u)

fig, axs = plt.subplots(1, 2, sharey=True)
xh = np.linspace(0, 1, 801)
for ax, N in zip(axs, (10, 40)):
    ax.plot(xh, u_tunak(xh, c, D), "k", lw=0.8, label="eksak")
    for skema, gaya in (("sentral", "o-"), ("upwind", "s--")):
        x, u = profil[N, skema]
        xb = np.concatenate([[0], x, [1]])
        ub = np.concatenate([[0], u, [1]])
        ax.plot(xb, ub, gaya, ms=2.5, label=skema)
    ax.set(xlabel="$x$", xlim=(0.5, 1),
           title=f"$N={N}$, $\\mathrm{{Pe}}={c / (N * D):g}$")
axs[0].set_ylabel("$u$ tunak")
axs[0].legend(loc="upper left")
fig.savefig("../gambar/bab08_peclet.pdf")
