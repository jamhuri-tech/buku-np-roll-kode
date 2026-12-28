import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f_sommerfeld(t, y, dx, c):
    """Kiri tetap u(0) = 0; kanan u_t + c u_x = 0; simpan x_1..x_N."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0                   # g0
    pL = -v[-1] / c               # u_x(L) = -u_t(L) / c
    up[-1] = u[-2] + 2 * dx * pL  # Neumann titik dengan data pL
    return np.concatenate([v, c**2 * (up - 2 * u + um) / dx**2])

def f_spons(t, y, dx, c, sigma):
    """u_tt = c^2 u_xx - sigma(x) u_t, kedua ujung tetap."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0                   # g0
    up[-1] = 0.0                  # gL
    return np.concatenate([v, c**2 * (up - 2 * u + um) / dx**2
                           - sigma * v])

def energi_dalam(u, v, dx, c, n):
    """Energi di titik x_1, ..., x_n (daerah fisis 0 <= x <= L)."""
    d = np.diff(np.concatenate([[0.0], u[:n]])) / dx
    return dx * np.sum(0.5 * v[:n]**2 + 0.5 * c**2 * d**2)

def awal(x, c):
    """Pulsa Gauss di x = 0.3 yang bergerak ke kanan."""
    u0 = np.exp(-200 * (x - 0.3)**2)
    return np.concatenate([u0, c * 400 * (x - 0.3) * u0])

L, c, ell, t_akhir = 1.0, 1.0, 0.5, 2.0
opsi = dict(method="DOP853", rtol=1e-8, atol=1e-10)
print("batas kanan               N   sisa energi di [0, L] pada t = 2")
for N in (100, 200, 400, 800):
    dx = L / N
    x = np.arange(1, N + 1) * dx
    y0 = awal(x, c)
    e0 = energi_dalam(y0[:N], y0[N:], dx, c, N)
    sol = solve_ivp(f_sommerfeld, (0, t_akhir), y0, args=(dx, c), **opsi)
    u, v = sol.y[:, -1].reshape(2, -1)
    sisa = energi_dalam(u, v, dx, c, N) / e0
    print(f"Sommerfeld             {N:4d}   {sisa:.2e}")

N = 400
dx = L / N
n_total = int(round((L + ell) / dx))
x = np.arange(1, n_total) * dx           # titik dalam [0, L + ell]
lapisan = np.clip((x - L) / ell, 0, None)
t_eval = np.linspace(0, t_akhir, 201)
simpan = {}
for s_maks in (0.0, 2.0, 10.0, 40.0, 200.0, 1000.0):
    sigma = s_maks * lapisan**2
    y0 = awal(x, c)
    e0 = energi_dalam(y0[:N], y0[n_total - 1:], dx, c, N)
    sol = solve_ivp(f_spons, (0, t_akhir), y0, args=(dx, c, sigma),
                    t_eval=t_eval, **opsi)
    u, v = sol.y.reshape(2, x.size, -1)
    sisa = energi_dalam(u[:, -1], v[:, -1], dx, c, N) / e0
    print(f"spons, sigma maks {s_maks:6.0f} {N:4d}   {sisa:.2e}")
    simpan[s_maks] = u

fig, axs = plt.subplots(1, 2, sharey=True, figsize=(4.843, 2.2))
for ax, s_maks in zip(axs, (2.0, 40.0)):
    ax.pcolormesh(x, t_eval, simpan[s_maks].T, shading="auto",
                  cmap="RdBu_r", vmin=-0.3, vmax=0.3, rasterized=True)
    ax.axvline(L, color="k", lw=0.6, ls="--")
    judul = f"$\\sigma_{{\\mathrm{{maks}}}}={s_maks:g}$"
    ax.set(xlabel="$x$", title=judul)
axs[0].set_ylabel("$t$")
fig.savefig("../gambar/bab09_serap.pdf")
