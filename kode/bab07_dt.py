import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D):
    """Ruas kanan du/dt = D(t) u_xx; D adalah fungsi waktu."""
    return D(t) * uxx(u, dx)

def eksak(x, tau):
    """Gauss Bab 1 dengan waktu efektif tau menggantikan D t."""
    s = 1 + 4 * tau
    return np.exp(-(x - 10.0)**2 / s) / np.sqrt(s)

L, N, D0, p, t_akhir = 20.0, 200, 0.1, 2.0, 10.0
dx = L / N
x = np.arange(N) * dx
D = lambda t: D0 * (1 + 0.9 * np.sin(2 * np.pi * t / p))
tau = lambda t: D0 * (t + 0.9 * p / (2 * np.pi)
                      * (1 - np.cos(2 * np.pi * t / p)))

t_eval = np.linspace(0, t_akhir, 201)
sol = solve_ivp(f, (0, t_akhir), eksak(x, 0.0), method="BDF",
                t_eval=t_eval, rtol=1e-8, atol=1e-11, args=(dx, D))
galat = max(np.abs(sol.y[:, k] - eksak(x, tau(t))).max()
            for k, t in enumerate(sol.t))
print(f"galat maks semua waktu: {galat:.3e}, nfev {sol.nfev}")

# Varians profil: sigma^2(t) = 1/2 + 2 tau(t)
massa = dx * sol.y.sum(axis=0)
var = dx * ((x[:, None] - 10.0)**2 * sol.y).sum(axis=0) / massa
print("  t     tau(t)    (var - 1/2)/2   massa")
for t in (1.0, 2.5, 5.0, 10.0):
    k = np.argmin(np.abs(sol.t - t))
    print(f"{t:5.1f}   {tau(t):.6f}   {(var[k] - 0.5) / 2:.6f}"
          f"      {massa[k]:.10f}")

# Waktu efektif: PDE yang sama dengan D = 1, diintegrasikan sampai tau
s1 = solve_ivp(f, (0, tau(t_akhir)), eksak(x, 0.0), method="BDF",
               rtol=1e-8, atol=1e-11, args=(dx, lambda t: 1.0))
print(f"selisih u(t_akhir) dengan D(t) dan u(tau(t_akhir)) dengan D = 1: "
      f"{np.abs(s1.y[:, -1] - sol.y[:, -1]).max():.3e}")

fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.plot(sol.t, D(sol.t), label="$D(t)$")
ax1.plot(sol.t, tau(sol.t) / t_akhir, label=r"$\tau(t)/10$")
ax1.plot(sol.t, D0 * sol.t / t_akhir, "k:", lw=0.8, label=r"$D_0t/10$")
ax1.set(xlabel="$t$")
ax1.legend(fontsize=7)
ax2.plot(sol.t, (var - 0.5) / 2, label=r"$(\sigma^2-\sigma_0^2)/2$")
ax2.plot(sol.t, tau(sol.t), "k:", lw=0.8, label=r"$\tau(t)$")
ax2.set(xlabel="$t$")
ax2.legend(fontsize=7)
fig.savefig("../gambar/bab07_dt.pdf")
