import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, y, dx, c):
    """u_t = v, v_t = c^2 u_xx; y = [u, v] (vektor blok)."""
    u, v = y.reshape(2, -1)
    return np.concatenate([v, c**2 * uxx(u, dx)])

def g(x, L):
    """Simpangan awal: Gauss periodik berpusat di x = L/2."""
    s = x % L - L / 2
    return np.exp(-4 * s**2)

def dalembert(x, t, c, L):
    """Solusi d'Alembert untuk u(x, 0) = g(x), u_t(x, 0) = 0."""
    return 0.5 * (g(x - c * t, L) + g(x + c * t, L))

def energi(u, v, dx, c):
    """e_h = dx sum(v_j^2 / 2 + c^2 (u_{j+1} - u_j)^2 / (2 dx^2))."""
    d = (np.roll(u, -1) - u) / dx
    return dx * np.sum(0.5 * v**2 + 0.5 * c**2 * d**2)

# Grid periodik x_j = j dx, j = 0, ..., N-1; y = [u_0..u_{N-1}, v_0..]
L, c, t_akhir = 10.0, 1.0, 3.0
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12)
print("   N   galat maks   orde   perubahan energi relatif")
galat_lama = None
for N in (50, 100, 200, 400):
    dx = L / N
    x = np.arange(N) * dx
    y0 = np.concatenate([g(x, L), np.zeros(N)])
    sol = solve_ivp(f, (0, t_akhir), y0, args=(dx, c), **opsi)
    u, v = sol.y[:, -1].reshape(2, -1)
    galat = np.abs(u - dalembert(x, t_akhir, c, L)).max()
    e0 = energi(y0[:N], y0[N:], dx, c)
    de = energi(u, v, dx, c) / e0 - 1
    orde = "  -  " if galat_lama is None else \
        f"{np.log2(galat_lama / galat):5.2f}"
    print(f"{N:4d}   {galat:.3e}   {orde}   {de:+.1e}")
    galat_lama = galat

# Gambar: profil pada beberapa waktu dan diagram ruang-waktu, N = 200
N = 200
dx = L / N
x = np.arange(N) * dx
y0 = np.concatenate([g(x, L), np.zeros(N)])
t_eval = np.linspace(0, 10, 201)
sol = solve_ivp(f, (0, 10), y0, args=(dx, c), t_eval=t_eval, **opsi)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
for k, t in enumerate((0.0, 2.0, 4.0)):
    i = np.searchsorted(t_eval, t)
    axs[0].plot(x, sol.y[:N, i] + 1.2 * k, "o", ms=1.2, color=f"C{k}")
    axs[0].plot(x, dalembert(x, t, c, L) + 1.2 * k, "k", lw=0.6)
    axs[0].text(7.0 if k == 0 else 5.0, 1.2 * k + 0.3, f"$t={t:g}$",
                ha="center")
axs[0].set(xlabel="$x$", ylabel="$u$ (digeser)", yticks=[],
           ylim=(-0.1, 3.6))
axs[1].pcolormesh(x, t_eval, sol.y[:N].T, shading="auto",
                  cmap="RdBu_r", vmin=-1, vmax=1, rasterized=True)
axs[1].set(xlabel="$x$", ylabel="$t$")
fig.savefig("../gambar/bab09_dalembert.pdf")
