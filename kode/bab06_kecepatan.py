import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux4(u, dx):
    """Turunan pertama central difference orde 4, periodik."""
    return (-np.roll(u, -2) + 8 * np.roll(u, -1)
            - 8 * np.roll(u, 1) + np.roll(u, 2)) / (12 * dx)

def f_adveksi(t, u, dx, a):
    """u_t + a(x) u_x = 0, a berupa array di titik grid."""
    return -a * ux4(u, dx)

def f_kekal(t, u, dx, a):
    """u_t + (a(x) u)_x = 0, bentuk konservatif."""
    return -ux4(a * u, dx)

def f_waktu(t, u, dx, a):
    """u_t + a(t) u_x = 0, a berupa fungsi waktu."""
    return -a(t) * ux4(u, dx)

L, N = 10.0, 200
dx = L / N
x = np.arange(N) * dx
u0 = lambda x: np.exp(-2 * (x - 5.0)**2)
a_x = lambda x: 1 + 0.5 * np.sin(2 * np.pi * x / L)

# Kecepatan a(x): dua bentuk persamaan
t_akhir = 4.0
t_eval = np.linspace(0, t_akhir, 81)
opsi = dict(t_eval=t_eval, method="DOP853", rtol=1e-8, atol=1e-10)
selang = (0, t_akhir)
sol_a = solve_ivp(f_adveksi, selang, u0(x), args=(dx, a_x(x)), **opsi)
sol_k = solve_ivp(f_kekal, selang, u0(x), args=(dx, a_x(x)), **opsi)

def mundur(sigma, xi, a):
    """Karakteristik ditelusuri mundur: dxi/dsigma = -a(xi)."""
    return -a(xi)

# Kaki karakteristik xi0(x, t) untuk semua titik grid sekaligus
xi0 = solve_ivp(mundur, selang, x, t_eval=t_eval, args=(a_x,),
                 method="DOP853", rtol=1e-12, atol=1e-12).y
eks_a = u0(xi0 % L)                              # u tetap sepanjang xi
eks_k = a_x(xi0) * u0(xi0 % L) / a_x(x)[:, None]   # a u tetap
g_a = np.abs(sol_a.y - eks_a).max()
g_k = np.abs(sol_k.y - eks_k).max()
mu = dx * sol_k.y.sum(axis=0)
print(f"a(x), adveksi    : galat {g_a:.2e}, max u akhir "
      f"{sol_a.y[:, -1].max():.4f}")
print(f"a(x), konservatif: galat {g_k:.2e}, max u akhir "
      f"{sol_k.y[:, -1].max():.4f}")
print(f"massa konservatif: {mu[0]:.12f} -> {mu[-1]:.12f}")
print(f"massa adveksi    : {dx * sol_a.y[:, 0].sum():.6f} -> "
      f"{dx * sol_a.y[:, -1].sum():.6f}")

# Kecepatan a(t) yang berganti tanda
t_akhir_w = 12.0
a_t = lambda t: 0.5 + 1.5 * np.cos(np.pi * t / 4)
alpha_t = lambda t: 0.5 * t + 6 / np.pi * np.sin(np.pi * t / 4)
tw = np.linspace(0, t_akhir_w, 121)
sol_w = solve_ivp(f_waktu, (0, t_akhir_w), u0(x), args=(dx, a_t),
                  t_eval=tw, method="DOP853", rtol=1e-8, atol=1e-10)
eks_w = u0((x[:, None] - alpha_t(tw)) % L)
print(f"a(t)             : galat {np.abs(sol_w.y - eks_w).max():.2e}, "
      f"nfev {sol_w.nfev}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.843, 2.4))
ax1.pcolormesh(x, t_eval, sol_a.y.T, shading="auto", rasterized=True,
               cmap="Blues")
maju = solve_ivp(lambda t, xi: a_x(xi), selang, np.arange(0, L, 0.5),
                 t_eval=t_eval, rtol=1e-10, atol=1e-10).y % L
maju[:, 1:][np.diff(maju) < 0] = np.nan          # putus saat melingkar
for xi in maju:
    ax1.plot(xi, t_eval, "k", lw=0.4)
ax1.set(xlabel="$x$", ylabel="$t$", title="$u_t+a(x)u_x=0$")
ax2.plot(x, u0(x), color="0.6", lw=0.8, label="$t=0$")
ax2.plot(x, sol_a.y[:, -1], label="adveksi")
ax2.plot(x, sol_k.y[:, -1], label="konservatif")
ax2.plot(x, eks_a[:, -1], "k:", lw=0.8, label="karakteristik")
ax2.plot(x, eks_k[:, -1], "k:", lw=0.8)
ax2.plot(x, a_x(x) / 2, "C2--", lw=0.8, label="$a(x)/2$")
ax2.set(xlabel="$x$", ylabel="$u$")
ax2.legend(loc="upper left", fontsize=7)
fig.savefig("../gambar/bab06_ax.pdf")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.843, 2.3),
                               width_ratios=(1, 2))
ax1.plot(a_t(tw), tw)
ax1.axvline(0, color="k", lw=0.5)
ax1.set(xlabel="$a(t)$", ylabel="$t$")
ax2.pcolormesh(x, tw, sol_w.y.T, shading="auto", rasterized=True,
               cmap="Blues")
ax2.plot((5 + alpha_t(tw)) % L, tw, "k.", ms=0.8)
ax2.set(xlabel="$x$", title="$u_t+a(t)u_x=0$")
fig.savefig("../gambar/bab06_at.pdf")
