import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# Dinding: x = 0 bidang simetri (terisolasi), x = L permukaan yang
# didinginkan udara bersuhu u_inf menurut hukum Newton.
L, N, D, beta, u_inf = 1.0, 50, 1.0, 2.0, 0.0
dx = L / N
x = np.arange(N + 1) * dx              # vertex-centered: x_0, ..., x_N
u0 = np.ones(N + 1)

def f(t, u, dx, D, beta, u_inf):
    """u_t = D u_xx; u_x(0) = 0, -u_x(L) = beta (u(L) - u_inf)."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                                      # Neumann kiri
    up[-1] = u[-2] - 2 * dx * beta * (u[-1] - u_inf)  # Robin kanan
    return D * (up - 2 * u + um) / dx**2

def akar(bi, n_akar):
    """n_akar akar pertama lambda tan(lambda) = bi."""
    g = lambda s: s * np.sin(s) - bi * np.cos(s)
    return np.array([brentq(g, n * np.pi + 1e-12, n * np.pi + np.pi / 2)
                     for n in range(n_akar)])

def deret(x, t, L, D, beta, n_suku=200):
    """Solusi deret untuk u0 = 1, u_inf = 0."""
    lam = akar(beta * L, n_suku)[:, None]
    c = 4 * np.sin(lam) / (2 * lam + np.sin(2 * lam))
    return np.sum(c * np.cos(lam * x / L)
                  * np.exp(-lam**2 * D * t / L**2), axis=0)

print("lambda_1..3:", np.round(akar(beta * L, 3), 6))
t_eval = [0.0, 0.02, 0.1, 0.3, 0.6, 1.0]
sol = solve_ivp(f, (0, 1), u0, method="BDF", t_eval=t_eval,
                dense_output=True, args=(dx, D, beta, u_inf),
                rtol=1e-9, atol=1e-12)
print("sukses:", sol.success, " nfev:", sol.nfev)
print("   t   u(0,t)    deret     galat maks")
for k, t in enumerate(sol.t[1:], 1):
    ue = deret(x, t, L, D, beta)
    e = np.abs(sol.y[:, k] - ue).max()
    print(f"{t:4.2f}  {sol.y[0, k]:.6f}  {ue[0]:.6f}  {e:.2e}")

# Uji orde pada t = 0.3
e_lama = None
for n in [25, 50, 100, 200]:
    h = L / n
    xn = np.arange(n + 1) * h
    s = solve_ivp(f, (0, 0.3), np.ones(n + 1), method="BDF",
                  args=(h, D, beta, u_inf), rtol=1e-10, atol=1e-12)
    e = np.abs(s.y[:, -1] - deret(xn, 0.3, L, D, beta)).max()
    orde = f"{np.log2(e_lama / e):.2f}" if e_lama else "-"
    print(f"N = {n:3d}: galat {e:.3e}, orde {orde}")
    e_lama = e

# Neraca energi: mu_h(1) - mu_h(0) = -D beta int_0^1 (u_N - u_inf) dt
mu_h = np.trapezoid(sol.y, dx=dx, axis=0)
keluar, _ = quad(lambda t: sol.sol(t)[-1] - u_inf, 0, 1, limit=200)
print(f"mu_h(1) - mu_h(0)         = {mu_h[-1] - mu_h[0]:.10f}")
print(f"-D beta int (u_N - u_inf) = {-D * beta * keluar:.10f}")

fig, (ax1, ax2) = plt.subplots(1, 2)
xh = np.linspace(0, L, 200)
for k, t in enumerate(sol.t):
    ax1.plot(x, sol.y[:, k], lw=0.9, label=f"$t={t:g}$")
    if k:
        ax1.plot(xh, deret(xh, t, L, D, beta), "k:", lw=0.6)
ax1.set(xlabel="$x$", ylabel="$u(x,t)$", ylim=(0, 1.05))
ax1.legend(fontsize=7, loc="lower left", ncol=2)
tt = np.linspace(0, 1, 201)
uu = sol.sol(tt)
ax2.plot(tt, uu[0], label="pusat $x=0$")
ax2.plot(tt, uu[-1], label="permukaan $x=L$")
ax2.plot(tt, np.trapezoid(uu, dx=dx, axis=0) / L, "--",
         label=r"rata-rata $\mu_h/L$")
tk = np.linspace(0.05, 1, 12)
ax2.plot(tk, [deret(0.0, t, L, D, beta)[0] for t in tk], "k.", ms=3,
         label="deret")
ax2.plot(tk, [deret(L, t, L, D, beta)[0] for t in tk], "k.", ms=3)
ax2.set(xlabel="$t$", ylabel="$u$", ylim=(0, 1.05))
ax2.legend(fontsize=7)
fig.savefig("../gambar/bab04_robin.pdf")
