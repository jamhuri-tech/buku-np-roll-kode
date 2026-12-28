import numpy as np
from scipy.integrate import solve_ivp, cumulative_simpson
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, y, dx, c, gamma, mu):
    """u_tt + 2 gamma u_t + mu^2 u = c^2 u_xx; y = [u, v]."""
    u, v = y.reshape(2, -1)
    return np.concatenate([v, c**2 * uxx(u, dx) - 2 * gamma * v
                           - mu**2 * u])

def energi(u, v, dx, c, mu):
    """e_h = dx sum(v^2 + c^2 (u_{j+1} - u_j)^2 / dx^2 + mu^2 u^2) / 2."""
    d = (np.roll(u, -1) - u) / dx
    return dx * np.sum(v**2 + c**2 * d**2 + mu**2 * u**2) / 2

def mode(x, t, k, omega, gamma):
    """Mode teredam: e^{-gamma t}(cos(omega t) + gamma/omega sin) sin."""
    a = np.cos(omega * t) + gamma / omega * np.sin(omega * t)
    return np.exp(-gamma * t) * a * np.sin(k * x)

# Uji 1: satu mode, k = 2 pi / L * 3, gamma = 0.2, mu = 0
L, c, gamma, mu = 2 * np.pi, 1.0, 0.2, 0.0
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12)
k = 3.0
print("   N   galat thd PDB diskret   galat thd PDP   orde")
galat_lama = None
for N in (32, 64, 128, 256):
    dx = L / N
    x = np.arange(N) * dx
    k_h2 = 4 / dx**2 * np.sin(k * dx / 2)**2      # k^2 diskret
    omega_h = np.sqrt(c**2 * k_h2 - gamma**2)
    omega = np.sqrt(c**2 * k**2 - gamma**2)
    y0 = np.concatenate([np.sin(k * x), np.zeros(N)])
    sol = solve_ivp(f, (0, 10), y0, args=(dx, c, gamma, mu), **opsi)
    u = sol.y[:N, -1]
    g_h = np.abs(u - mode(x, 10, k, omega_h, gamma)).max()
    g = np.abs(u - mode(x, 10, k, omega, gamma)).max()
    orde = "  -" if galat_lama is None else \
        f"{np.log2(galat_lama / g):5.2f}"
    print(f"{N:4d}        {g_h:.2e}            {g:.2e}     {orde}")
    galat_lama = g

# Uji 2: neraca energi de_h/dt = -2 gamma dx sum(v^2), pulsa Gauss
L, N, gamma = 20.0, 400, 1.0
dx = L / N
x = np.arange(N) * dx
y0 = np.concatenate([np.exp(-4 * (x - L / 2)**2), np.zeros(N)])
t = np.linspace(0, 5, 501)
sol = solve_ivp(f, (0, 5), y0, args=(dx, c, gamma, mu), t_eval=t,
                **opsi)
u, v = sol.y.reshape(2, N, -1)
e = np.array([energi(u[:, i], v[:, i], dx, c, mu)
              for i in range(t.size)])
hilang = cumulative_simpson(2 * gamma * dx * np.sum(v**2, axis=0), x=t,
                            initial=0)
print(f"e_h(5)/e_h(0) = {e[-1] / e[0]:.4f};"
      f" selisih neraca maks / e_h(0) ="
      f" {np.abs(e - e[0] + hilang).max() / e[0]:.1e}")

# Uji 3: gamma besar -> difusi dengan D = c^2 / (2 gamma)
fig, axs = plt.subplots(1, 2, sharey=True, figsize=(4.843, 2.2))
for ax, gamma in zip(axs, (0.5, 5.0)):
    t_eval = [0, 2, 5, 10]
    sol = solve_ivp(f, (0, 10), y0, args=(dx, c, gamma, mu),
                    t_eval=t_eval, **opsi)
    D = c**2 / (2 * gamma)
    for i, ti in enumerate(t_eval):
        ax.plot(x, sol.y[:N, i], color=f"C{i}", label=f"$t={ti:g}$")
        if gamma > 1 and ti > 0:
            s = 1 + 16 * D * ti
            panas = np.exp(-4 * (x - L / 2)**2 / s) / np.sqrt(s)
            ax.plot(x, panas, "k:", lw=0.8)
    ax.set(xlabel="$x$", title=f"$\\gamma={gamma:g}$", xlim=(0, L))
    if gamma > 1:
        u10 = sol.y[:N, -1]
        s = 1 + 16 * D * 10
        panas = np.exp(-4 * (x - L / 2)**2 / s) / np.sqrt(s)
        print(f"gamma = {gamma:g}: puncak t = 10 telegraf"
              f" {u10.max():.4f}, panas {panas.max():.4f}")
axs[0].set_ylabel("$u$")
axs[0].legend()
fig.savefig("../gambar/bab09_telegraf.pdf")
