import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Batang terisolasi 0 <= x <= L, mula-mula panas di x < a.
L, N, D, a = 1.0, 50, 0.1, 0.3
dx = L / N
xt = np.arange(N + 1) * dx             # vertex-centered: x_0, ..., x_N
xs = (np.arange(N) + 0.5) * dx         # cell-centered: pusat sel
u0t = np.where(xt < a, 1.0, 0.0)
u0t[np.isclose(xt, a)] = 0.5           # nilai tengah di loncatan
u0s = np.where(xs < a, 1.0, 0.0)

def f_titik(t, u, dx, D):
    """Terisolasi pada grid vertex-centered: cermin u_{-1} = u_1."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                  # Neumann kiri, u_x = 0
    up[-1] = u[-2]                # Neumann kanan, u_x = 0
    return D * (up - 2 * u + um) / dx**2

def f_sel(t, u, dx, D):
    """Terisolasi pada grid cell-centered: cermin u_{-1} = u_0."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[0]                  # Neumann kiri, u_x = 0
    up[-1] = u[-1]                # Neumann kanan, u_x = 0
    return D * (up - 2 * u + um) / dx**2

def deret(x, t, L, D, a, n_suku=2000):
    """Deret Fourier kosinus untuk kondisi awal tangga 1 di x < a."""
    n = np.arange(1, n_suku + 1)[:, None]
    k = n * np.pi / L
    c = 2 * np.sin(k * a) / (n * np.pi)
    return a / L + np.sum(c * np.cos(k * x) * np.exp(-D * k**2 * t),
                          axis=0)

t_eval = [0.0, 0.05, 0.2, 1.0, 5.0]
opsi = dict(method="BDF", rtol=1e-9, atol=1e-12, t_eval=t_eval)
st = solve_ivp(f_titik, (0, 5), u0t, args=(dx, D), **opsi)
ss = solve_ivp(f_sel, (0, 5), u0s, args=(dx, D), **opsi)
sx = solve_ivp(f_sel, (0, 5), u0t, args=(dx, D), **opsi)   # salah

print("   t   galat titik  galat sel")
for k, t in enumerate(t_eval[1:], 1):
    et = np.abs(st.y[:, k] - deret(xt, t, L, D, a)).max()
    es = np.abs(ss.y[:, k] - deret(xs, t, L, D, a)).max()
    print(f"{t:4.2f}   {et:.3e}    {es:.3e}")

print("massa:  titik, jumlah  titik, trapesium  sel, jumlah")
for k, t in enumerate(t_eval):
    m1 = dx * st.y[:, k].sum()
    m2 = np.trapezoid(st.y[:, k], dx=dx)
    m3 = dx * ss.y[:, k].sum()
    print(f"t={t:4.2f}  {m1:.15f}  {m2:.15f}  {m3:.15f}")
print(f"nilai akhir (eksak a/L = {a / L}):")
print(f"  titik {st.y[:, -1].mean():.6f}, sel {ss.y[:, -1].mean():.6f},"
      f" cermin sel di grid titik {sx.y[:, -1].mean():.6f}")

# Penyimpangan massa sebagai fungsi waktu
tt = np.linspace(0, 5, 201)
pt = solve_ivp(f_titik, (0, 5), u0t, args=(dx, D), method="BDF",
               rtol=1e-9, atol=1e-12, t_eval=tt)
ps = solve_ivp(f_sel, (0, 5), u0s, args=(dx, D), method="BDF",
               rtol=1e-9, atol=1e-12, t_eval=tt)
m0 = a
d1 = np.abs(dx * pt.y.sum(axis=0) - m0)
d2 = np.abs(np.trapezoid(pt.y, dx=dx, axis=0) - m0)
d3 = np.abs(dx * ps.y.sum(axis=0) - m0)

fig, (ax1, ax2) = plt.subplots(1, 2)
xh = np.linspace(0, L, 400)
for k, t in enumerate(t_eval):
    ax1.plot(xt, st.y[:, k], lw=0.9, label=f"$t={t:g}$")
    if k:
        ax1.plot(xh, deret(xh, t, L, D, a), "k:", lw=0.6)
ax1.set(xlabel="$x$", ylabel="$u(x,t)$")
ax1.legend(fontsize=7)
ax2.semilogy(tt, d1 + 1e-17, label=r"titik, $\Delta x\sum_j u_j$")
ax2.semilogy(tt, d2 + 1e-17, label="titik, trapesium")
ax2.semilogy(tt, d3 + 1e-17, "--", label=r"sel, $\Delta x\sum_j u_j$")
ax2.set(xlabel="$t$", ylabel=r"$|\mu(t)-\mu(0)|$", ylim=(1e-17, 1))
ax2.legend(fontsize=7)
fig.savefig("../gambar/bab04_terisolasi.pdf")
