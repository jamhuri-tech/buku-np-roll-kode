import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f_tetap(t, y, dx, c):
    """Tali ujung tetap u(0) = u(L) = 0; simpan x_1, ..., x_{N-1}."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0                   # g0
    up[-1] = 0.0                  # gL
    return np.concatenate([v, c**2 * (up - 2 * u + um) / dx**2])

def f_bebas(t, y, dx, c):
    """Tali ujung bebas u_x(0) = u_x(L) = 0; simpan x_0, ..., x_N."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                  # cermin, p0 = 0
    up[-1] = u[-2]                # cermin, pL = 0
    return np.concatenate([v, c**2 * (up - 2 * u + um) / dx**2])

def pulsa(x):
    """Pulsa Gauss berpusat di x = 0.3."""
    return np.exp(-200 * (x - 0.3)**2)

def bayangan(x, t, c, L, tanda):
    """Metode bayangan: pulsa ke kanan dan pantulannya di x = L.

    tanda = -1 untuk ujung tetap, +1 untuk ujung bebas."""
    return pulsa(x - c * t) + tanda * pulsa(2 * L - x - c * t)

def energi(ub, v, w, dx, c):
    """e_h = sum(w v^2) / 2 + c^2 sum((u_{j+1} - u_j)^2) / (2 dx).

    ub memuat semua titik x_0, ..., x_N, termasuk nilai batas."""
    return (np.sum(w * v**2) + c**2 * np.sum(np.diff(ub)**2) / dx) / 2

L, c, N = 1.0, 1.0, 400
dx = L / N
opsi = dict(method="DOP853", rtol=1e-9, atol=1e-11)
t_eval = np.linspace(0, 1.6, 161)
hasil = {}
print("ujung   tanda   galat maks t = 1   e_h(1.6) / e_h(0) - 1")
for nama, fungsi, x, tanda in (
        ("tetap", f_tetap, np.arange(1, N) * dx, -1),
        ("bebas", f_bebas, np.arange(N + 1) * dx, +1)):
    # Pulsa ke kanan: u_t = -c u_x pada t = 0
    u0 = pulsa(x)
    v0 = c * 400 * (x - 0.3) * u0
    sol = solve_ivp(fungsi, (0, 1.6), np.concatenate([u0, v0]),
                    args=(dx, c), t_eval=t_eval, **opsi)
    u, v = sol.y.reshape(2, x.size, -1)
    k = np.searchsorted(t_eval, 1.0)
    galat = np.abs(u[:, k] - bayangan(x, 1.0, c, L, tanda)).max()
    if nama == "tetap":           # tambahkan u_0 = u_N = 0
        w = np.full(x.size, dx)
        ub0, ub = np.pad(u0, 1), np.pad(u[:, -1], 1)
    else:                         # bobot trapesium (grid titik)
        w = np.full(x.size, dx)
        w[[0, -1]] = dx / 2
        ub0, ub = u0, u[:, -1]
    de = energi(ub, v[:, -1], w, dx, c) / energi(ub0, v0, w, dx, c) - 1
    print(f"{nama:6s}   {tanda:+d}      {galat:.2e}        {de:+.1e}")
    hasil[nama] = (x, u)

fig, axs = plt.subplots(1, 2, sharey=True, figsize=(4.843, 2.2))
for ax, nama in zip(axs, ("tetap", "bebas")):
    x, u = hasil[nama]
    ax.pcolormesh(x, t_eval, u.T, shading="auto", cmap="RdBu_r",
                  vmin=-1.2, vmax=1.2, rasterized=True)
    ax.set(xlabel="$x$", title=f"ujung {nama}")
axs[0].set_ylabel("$t$")
fig.savefig("../gambar/bab09_pantul.pdf")
