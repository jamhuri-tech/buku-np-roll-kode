import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f(t, u, dx, D, r):
    """Fisher-KPP u_t = D u_xx + r u (1 - u), kedua ujung terisolasi."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                  # cermin titik: u_x(0) = 0
    up[-1] = u[-2]                # cermin titik: u_x(L) = 0
    return D * (up - 2 * u + um) / dx**2 + r * u * (1 - u)

def posisi(x, u, aras=0.5):
    """Posisi muka gelombang: x tempat u turun melewati aras."""
    j = np.argmax(u < aras)
    s = (u[j - 1] - aras) / (u[j - 1] - u[j])
    return x[j - 1] + s * (x[j] - x[j - 1])

def u_az(x, t, x0):
    """Solusi Ablowitz-Zeppetella (D = r = 1), laju 5 / sqrt(6)."""
    z = x - 5 / np.sqrt(6) * t - x0
    return 1 / (1 + np.exp(z / np.sqrt(6)))**2

# Grid titik x_0, ..., x_N (Neumann); Jacobian tridiagonal
L, N, D, r = 200.0, 800, 1.0, 1.0
dx = L / N
x = np.arange(N + 1) * dx
pola = sparse.diags([1, 1, 1], [-1, 0, 1], shape=(N + 1, N + 1))
opsi = dict(method="BDF", jac_sparsity=pola, rtol=1e-8, atol=1e-10)

# 1) Kondisi awal tangga: laju menuju 2 sqrt(D r) dari bawah
u0 = np.where(x < 10, 1.0, 0.0)
sol = solve_ivp(f, (0, 60), u0, dense_output=True, args=(dx, D, r),
                **opsi)
t_g = np.linspace(0, 60, 601)
xf = np.array([posisi(x, sol.sol(t)) for t in t_g])
laju = np.gradient(xf, t_g)
c_min = 2 * np.sqrt(D * r)
print(f"nfev {sol.nfev}, njev {sol.njev}; c_min = 2 sqrt(D r) = {c_min}")
print("   t   laju terukur   c_min - 3/(2t)")
for t in (10, 20, 40, 60):
    k = np.searchsorted(t_g, t)
    print(f"  {t:2d}     {laju[k]:.4f}        {c_min - 1.5 / t:.4f}")

# 2) Profil eksak Ablowitz-Zeppetella, uji orde
print("Ablowitz-Zeppetella, t = 20:")
print("    N    galat maks     laju (eksak 5/sqrt(6) = "
      f"{5 / np.sqrt(6):.5f})")
for Nk in (200, 400, 800, 1600):
    La = 100.0
    dk = La / Nk
    xk = np.arange(Nk + 1) * dk
    pk = sparse.diags([1, 1, 1], [-1, 0, 1], shape=(Nk + 1, Nk + 1))
    s = solve_ivp(f, (0, 20), u_az(xk, 0, 30), method="BDF",
                  jac_sparsity=pk, rtol=1e-10, atol=1e-12,
                  t_eval=[10, 20], args=(dk, D, r))
    g = np.abs(s.y[:, -1] - u_az(xk, 20, 30)).max()
    c_az = (posisi(xk, s.y[:, 1]) - posisi(xk, s.y[:, 0])) / 10
    print(f"  {Nk:4d}   {g:.3e}      {c_az:.5f}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.4, 1])
for t in range(0, 61, 10):
    ax1.plot(x, sol.sol(t), color=plt.cm.viridis(t / 70), lw=0.9)
    ax1.text(xf[10 * t] + 1, 0.5, f"$t={t}$", fontsize=6, rotation=90,
             va="center")
ax1.set(xlabel="$x$", ylabel="$u$", xlim=(0, 150))
ax2.plot(t_g[20:], laju[20:], label="terukur")
ax2.plot(t_g[20:], c_min - 1.5 / t_g[20:], "--", label="$2-3/(2t)$")
ax2.axhline(c_min, color="k", lw=0.6, ls=":")
ax2.set(xlabel="$t$", ylabel="laju muka $\\mathrm{d} x_f/\\mathrm{d} t$",
        ylim=(1.7, 2.05))
ax2.legend(loc="lower right")
fig.savefig("../gambar/bab08_fisher.pdf")
