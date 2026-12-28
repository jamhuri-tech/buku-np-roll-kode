import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Grid periodik bersama untuk dua PDP
L, N = 10.0, 200
dx = L / N
x = np.arange(N) * dx

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def panas(t, u, dx, D):
    """Persamaan panas: du/dt = D u_xx."""
    return D * uxx(u, dx)

def transport(t, u, dx, c):
    """Persamaan transport: du/dt = -c u_x."""
    return -c * ux(u, dx)

# Persamaan panas: dua puncak dengan lebar berbeda
D = 0.1
up0 = np.exp(-4 * (x - 3)**2) + 0.6 * np.exp(-(x - 7)**2)
tp = np.linspace(0, 10, 201)
sp = solve_ivp(panas, (0, 10), up0, method="BDF", t_eval=tp,
               args=(dx, D), rtol=1e-6, atol=1e-8)

# Persamaan transport: Gauss bergerak ke kanan dan melingkar
c = 1.0
ut0 = np.exp(-(x - 2)**2)
tt = np.linspace(0, 15, 301)
st = solve_ivp(transport, (0, 15), ut0, t_eval=tt, args=(dx, c),
               rtol=1e-6, atol=1e-8)
xs = (x - c * 15) % L
galat = np.max(np.abs(st.y[:, -1] - np.exp(-(xs - 2)**2)))
massa = dx * sp.y.sum(axis=0)
print("bentuk sol.y  :", sp.y.shape, st.y.shape)
print(f"panas: massa awal {massa[0]:.10f}, akhir {massa[-1]:.10f}")
print(f"transport: galat pada t = 15 adalah {galat:.2e}")
print("figure.figsize:", plt.rcParams["figure.figsize"])

# Gambar 1: profil pada beberapa waktu
fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
warna = plt.cm.viridis(np.linspace(0, 0.9, 5))
for w, t in zip(warna, [0, 0.5, 2, 5, 10]):
    k = np.argmin(np.abs(sp.t - t))
    ax1.plot(x, sp.y[:, k], color=w, label=f"$t={t:g}$")
for w, t in zip(warna[::2], [0, 3, 6]):
    k = np.argmin(np.abs(st.t - t))
    ax2.plot(x, st.y[:, k], color=w, label=f"$t={t:g}$")
ax1.set(xlabel="$x$", ylabel="$u(x,t)$", title="panas")
ax2.set(xlabel="$x$", title="transport")
ax1.set_ylim(-0.03, 1.3)
ax1.legend(ncols=3, loc="upper center", columnspacing=0.8)
ax2.legend(ncols=3, loc="upper center", columnspacing=0.8)
fig.savefig("../gambar/bab02_profil.pdf")

# Gambar 2: diagram ruang-waktu, pcolormesh + contour
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.6), sharey=False)
for ax, s, judul in zip(axs, [sp, st], ["panas", "transport"]):
    pc = ax.pcolormesh(x, s.t, s.y.T, shading="auto", vmin=0, vmax=1,
                       rasterized=True)
    ax.contour(x, s.t, s.y.T, levels=[0.1, 0.3, 0.5, 0.7, 0.9],
               colors="w", linewidths=0.4)
    ax.set(xlabel="$x$", ylabel="$t$", title=judul)
fig.colorbar(pc, ax=axs, label="$u(x,t)$", shrink=0.9)
fig.savefig("../gambar/bab02_ruangwaktu.pdf")
