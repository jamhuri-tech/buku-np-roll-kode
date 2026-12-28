import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def div_flux2(qx, qy, dx, dy):
    """Beda flux 2D; qx[i,k] di (i+1/2, k), qy[i,k] di (i, k+1/2)."""
    return ((qx - np.roll(qx, 1, axis=0)) / dx
            + (qy - np.roll(qy, 1, axis=1)) / dy)

def van_leer(a, b):
    """Limiter van Leer: rata-rata harmonik 2ab / (a + b) jika ab > 0."""
    ab = a * b
    return np.where(ab > 0, 2 * ab / np.where(ab > 0, a + b, 1.0), 0.0)

def tanpa_limiter(a, b):
    """Kemiringan sentral (a + b) / 2, tanpa pembatas."""
    return 0.5 * (a + b)

def fluks_upwind(u, c, axis, limiter):
    """Flux c u di sisi kanan/atas sel sepanjang axis, c di sisi itu."""
    um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
    s = 0.0 * u if limiter is None else limiter(u - um, up - u)
    ul = u + 0.5 * s                           # dari sel i
    ur = np.roll(u - 0.5 * s, -1, axis=axis)   # dari sel i + 1
    return np.where(c > 0, c * ul, c * ur)

def f(t, y, shape, h, a, b, limiter):
    """u_t = -(a u)_x - (b u)_y dalam bentuk flux."""
    u = y.reshape(shape)
    qx = fluks_upwind(u, a, 0, limiter)
    qy = fluks_upwind(u, b, 1, limiter)
    return -div_flux2(qx, qy, h, h).ravel()

def grid(N):
    """Pusat sel [0, 1]^2 dan kecepatan rotasi di sisi sel."""
    h = 1.0 / N
    x = (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    a = -2 * np.pi * (Y - 0.5)                 # tidak bergantung x
    b = 2 * np.pi * (X - 0.5)                  # tidak bergantung y
    return X, Y, h, a, b

def tiga_benda(X, Y):
    """Silinder bertakik, kerucut, dan bukit kosinus."""
    r0 = 0.15
    r = lambda x0, y0: np.hypot(X - x0, Y - y0) / r0
    silinder = (r(0.5, 0.75) <= 1) & ((np.abs(X - 0.5) >= 0.025)
                                      | (Y >= 0.85))
    kerucut = np.maximum(1 - r(0.5, 0.25), 0)
    bukit = 0.25 * (1 + np.cos(np.pi * np.minimum(r(0.25, 0.5), 1)))
    return silinder + kerucut + bukit

def putar(N, u0, limiter, t_akhir):
    """Jalankan rotasi; kembalikan u, perubahan massa, dan nfev."""
    X, Y, h, a, b = grid(N)
    awal = u0(X, Y)
    sol = solve_ivp(f, (0, t_akhir), awal.ravel(), method="RK45",
                    t_eval=[t_akhir], rtol=1e-5, atol=1e-7,
                    args=(X.shape, h, a, b, limiter))
    u = sol.y[:, -1].reshape(X.shape)
    return u, awal, h**2 * (u.sum() - awal.sum()), sol.nfev

skema = {"upwind 1": None, "tanpa limiter": tanpa_limiter,
         "van Leer": van_leer}
print("tiga benda, satu putaran (t = 1), N = 100")
print("  skema          galat L1   min u    max u    dmassa    nfev")
simpan = {}
for nama, lim in skema.items():
    u, awal, dm, nfev = putar(100, tiga_benda, lim, 1.0)
    simpan[nama] = u
    print(f"  {nama:13s}  {np.abs(u - awal).mean():.3e}  "
          f"{u.min():7.4f}  {u.max():7.4f}  {dm:8.1e}  {nfev:5d}")
simpan["awal"] = awal

def bukit_gauss(X, Y):
    """Gauss mulus berpusat di (0.5, 0.7), simpangan baku 0.06."""
    return np.exp(-((X - 0.5)**2 + (Y - 0.7)**2) / (2 * 0.06**2))

print("Gauss mulus, satu putaran: galat L1")
print("  skema          N=50      N=100     N=200     orde")
for nama, lim in skema.items():
    e = []
    for N in (50, 100, 200):
        u, awal, dm, nfev = putar(N, bukit_gauss, lim, 1.0)
        e.append(np.abs(u - awal).mean())
    print(f"  {nama:13s} " + " ".join(f"{v:.3e}" for v in e)
          + f"  {np.log2(e[0] / e[1]):.2f}  {np.log2(e[1] / e[2]):.2f}")

X, Y, h, a, b = grid(100)
fig, axs = plt.subplots(2, 3, figsize=(4.843, 3.4),
                        width_ratios=[1, 1, 1.25])
urut = ["awal", "upwind 1", "tanpa limiter", "van Leer"]
for ax, nama in zip(axs[:, :2].flat, urut):
    pc = ax.pcolormesh(X, Y, simpan[nama], cmap="viridis", vmin=0,
                       vmax=1, shading="nearest", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(nama)
fig.colorbar(pc, ax=axs[:, :2], shrink=0.6, pad=0.02)
k = 70                                         # y = 0.705
i = 50                                         # x = 0.505
for nama, gaya in zip(urut, ("k-", "C0-", "C1-", "C3-")):
    axs[0, 2].plot(X[:, 0], simpan[nama][:, k], gaya, lw=0.8)
    axs[1, 2].plot(Y[0], simpan[nama][i], gaya, lw=0.8, label=nama)
axs[0, 2].set(xlim=(0.25, 0.75), ylim=(-0.25, 1.75), xlabel="$x$",
              title="$y=0.705$")
axs[1, 2].set(xlim=(0, 1), ylim=(-0.25, 2.6), xlabel="$y$",
              title="$x=0.505$")
axs[1, 2].legend(fontsize=6, loc="upper left", ncol=1)
fig.savefig("../gambar/bab17_rotasi.pdf")
