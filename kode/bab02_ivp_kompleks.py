import textwrap
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx):
    """Ruas kanan kompleks: du/dt = i u_xx."""
    return 1j * uxx(u, dx)

def eksak(x, t, x0, k0, a):
    """Paket Gauss bebas untuk u_t = i u_xx pada garis tak hingga."""
    s = a**2 + 4j * t
    return (a / np.sqrt(s) * np.exp(1j * (k0 * x - k0**2 * t))
            * np.exp(-(x - x0 - 2 * k0 * t)**2 / s))

L, x0, k0, a = 50.0, 15.0, 1.0, 2.0
t_eval = [0, 1.5, 3]
for N in [500, 1000]:
    dx = L / N
    x = np.arange(N) * dx
    u0 = eksak(x, 0, x0, k0, a)
    sol = solve_ivp(f, (0, 3), u0, t_eval=t_eval, args=(dx,),
                    rtol=1e-8, atol=1e-10)
    u3 = sol.y[:, -1]
    galat = np.max(np.abs(u3 - eksak(x, 3, x0, k0, a)))
    mu0 = dx * np.sum(np.abs(u0)**2)
    mu3 = dx * np.sum(np.abs(u3)**2)
    print(f"N = {N:4d}: nfev = {sol.nfev:5d}, galat = {galat:.2e}, "
          f"|mu(3) - mu(0)| = {abs(mu3 - mu0):.1e}")
print("dtype u0:", u0.dtype, " dtype sol.y:", sol.y.dtype)

try:
    solve_ivp(f, (0, 3), u0, method="LSODA", args=(dx,))
except ValueError as e:
    print(textwrap.fill("LSODA: " + str(e), 64))

fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
ax1.plot(x, u0.real, lw=0.6, label="$\\mathrm{Re}\\,u$")
ax1.plot(x, u0.imag, lw=0.6, label="$\\mathrm{Im}\\,u$")
ax1.plot(x, np.abs(u0), "k", label="$|u|$")
ax1.set(xlabel="$x$", ylabel="$u(x,0)$", xlim=(7, 23))
ax1.legend(loc="lower right")
for k, t in enumerate(sol.t):
    ax2.plot(x, np.abs(sol.y[:, k]), label=f"$t={t:g}$")
ax2.plot(x, np.abs(eksak(x, 3, x0, k0, a)), "k--", lw=0.8,
         label="eksak, $t=3$")
ax2.set(xlabel="$x$", ylabel="$|u(x,t)|$")
ax2.legend()
fig.savefig("../gambar/bab02_ivp_kompleks.pdf")
