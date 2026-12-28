import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, u, dx, D, lam, s):
    """u_t = D u_xx - lam u + s, Dirichlet u(0) = u(L) = 0."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0                   # g0
    up[-1] = 0.0                  # gL
    return D * (up - 2 * u + um) / dx**2 - lam * u + s

def tunak(t, u, dx, D, lam, s):
    """Event: berhenti saat max |du/dt| turun ke 1e-6."""
    return np.abs(f(t, u, dx, D, lam, s)).max() - 1e-6

tunak.terminal = True

def u_tunak(x, L, D, lam, s0):
    """Solusi D u'' - lam u + s0 = 0 dengan u(0) = u(L) = 0."""
    kap = np.sqrt(lam / D)
    return s0 / lam * (1 - np.cosh(kap * (x - L / 2))
                       / np.cosh(kap * L / 2))

# Hanya titik dalam x_1, ..., x_{N-1} yang kita simpan (Dirichlet)
L, N, D = 1.0, 50, 0.1
dx = L / N
x = np.arange(1, N) * dx
opsi = dict(method="BDF", rtol=1e-8, atol=1e-11)

# 1) Peluruhan + sumber dari u = 0 menuju keadaan tunak
lam, s0 = 1.0, 1.0
sol = solve_ivp(f, (0, 50), np.zeros(N - 1), events=tunak,
                dense_output=True, args=(dx, D, lam, s0), **opsi)
t_s = sol.t_events[0][0]
laju = lam + 4 * D / dx**2 * np.sin(np.pi * dx / (2 * L))**2
g = np.abs(sol.y[:, -1] - u_tunak(x, L, D, lam, s0)).max()
print(f"tunak tercapai pada t = {t_s:.3f}; laju mode lambat "
      f"{laju:.5f} (kontinu {lam + D * np.pi**2 / L**2:.5f})")
print(f"galat terhadap solusi tunak eksak: {g:.3e}")

print("uji orde keadaan tunak:")
for Nk in (25, 50, 100, 200):
    xk = np.arange(1, Nk) * (L / Nk)
    s = solve_ivp(f, (0, 50), np.zeros(Nk - 1), events=tunak,
                  method="BDF", rtol=1e-10, atol=1e-13,
                  args=(L / Nk, D, lam, s0))
    gk = np.abs(s.y[:, -1] - u_tunak(xk, L, D, lam, s0)).max()
    print(f"  N = {Nk:3d}: galat {gk:.3e}")

# 2) Pertumbuhan r u (lam = -r): ukuran kritis r_c = D pi^2 / L^2
r_c = D * np.pi**2 / L**2
u0 = 0.01 * np.exp(-100 * (x - 0.3)**2)
t_g = np.linspace(0, 10, 101)
print(f"r_c = D pi^2 / L^2 = {r_c:.5f}")
print("  r/r_c   laju terukur   r - lambda_1 (diskret)")
populasi = {}
for rasio in (0.8, 1.0, 1.2):
    r = rasio * r_c
    s = solve_ivp(f, (0, 10), u0, t_eval=t_g, args=(dx, D, -r, 0.0),
                  **opsi)
    massa = dx * s.y.sum(axis=0)
    populasi[rasio] = massa
    terukur = np.polyfit(t_g[50:], np.log(massa[50:]), 1)[0]
    teori = r - 4 * D / dx**2 * np.sin(np.pi * dx / (2 * L))**2
    print(f"  {rasio:4.1f}   {terukur:+.6f}      {teori:+.6f}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.3, 1])
xb = np.concatenate([[0], x, [L]])
for t in (0.25, 0.5, 1.0, 2.0, t_s):
    ub = np.concatenate([[0], sol.sol(t), [0]])
    ax1.plot(xb, ub, label=f"$t={t:.2f}$")
ax1.plot(xb, u_tunak(xb, L, D, lam, s0), "k:", lw=0.8, label="tunak")
ax1.set(xlabel="$x$", ylabel="$u$", ylim=(0, 0.9))
ax1.legend(fontsize=7, ncol=3, loc="upper center")
for rasio, massa in populasi.items():
    ax2.semilogy(t_g, massa / massa[0], label=f"$r={rasio:g}\\,r_c$")
ax2.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
ax2.minorticks_off()
ax2.set(xlabel="$t$", ylabel="$massa(t)/massa(0)$")
ax2.legend(fontsize=7)
fig.savefig("../gambar/bab07_sumber.pdf")
