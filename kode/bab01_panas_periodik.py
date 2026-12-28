import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Grid periodik: x_j = j*dx, j = 0, ..., N-1 (x = L tidak kita simpan)
L, N, D = 10.0, 200, 0.1
dx = L / N
x = np.arange(N) * dx
u0 = np.exp(-(x - 5.0)**2)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D):
    """Ruas kanan sistem PDB: du/dt = D u_xx."""
    return D * uxx(u, dx)

def eksak(x, t, D):
    """Solusi eksak pada garis tak hingga (pusat x = 5)."""
    s = 1 + 4 * D * t
    return np.exp(-(x - 5.0)**2 / s) / np.sqrt(s)

t_eval = [0.0, 1.0, 2.5, 5.0]
opsi = dict(rtol=1e-6, atol=1e-8)
sol = solve_ivp(f, (0, 5), u0, method="BDF", t_eval=t_eval,
                args=(dx, D), **opsi)
print("sukses:", sol.success, " nfev:", sol.nfev, " njev:", sol.njev)

print("  t  puncak    eksak     galat maks  massa")
for k, t in enumerate(sol.t):
    u = sol.y[:, k]
    galat = np.max(np.abs(u - eksak(x, t, D)))
    massa = dx * np.sum(u)
    print(f"{t:3.1f}  {u.max():.6f}  {eksak(5.0, t, D):.6f}  "
          f"{galat:.2e}    {massa:.10f}")

for metode in ["RK45", "BDF"]:
    s = solve_ivp(f, (0, 5), u0, method=metode, args=(dx, D), **opsi)
    print(f"{metode:5s}: nfev = {s.nfev:5d}, langkah = {len(s.t) - 1}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.4, 1])
for k, t in enumerate(sol.t):
    ax1.plot(x, sol.y[:, k], label=f"$t={t:g}$")
    ax2.plot(x, sol.y[:, k] - eksak(x, t, D))
ax1.plot(x, eksak(x, 5.0, D), "k--", lw=0.8, label="eksak, $t=5$")
ax1.set(xlabel="$x$", ylabel="$u(x,t)$")
ax1.legend()
ax2.set(xlabel="$x$", ylabel="$u_j(t)-u(x_j,t)$")
ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
fig.savefig("../gambar/bab01_panas_periodik.pdf")
