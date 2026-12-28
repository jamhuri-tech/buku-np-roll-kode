import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def upwind1(u, h, c, axis):
    """Turunan upwind orde 1 sepanjang axis untuk suku c u_x."""
    um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
    return np.where(c > 0, u - um, up - u) / h

def upwind3(u, h, c, axis):
    """Turunan upwind orde 3 sepanjang axis untuk suku c u_x."""
    um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
    umm, upp = np.roll(u, 2, axis=axis), np.roll(u, -2, axis=axis)
    kiri = 2 * up + 3 * u - 6 * um + umm
    kanan = -upp + 6 * up - 3 * u - 2 * um
    return np.where(c > 0, kiri, kanan) / (6 * h)

def sentral4(u, h, c, axis):
    """Turunan central difference orde 4 sepanjang axis."""
    um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
    umm, upp = np.roll(u, 2, axis=axis), np.roll(u, -2, axis=axis)
    return (-upp + 8 * up - 8 * um + umm) / (12 * h)

def f(t, y, shape, h, a, b, turunan):
    """u_t = -a u_x - b u_y, periodik di kedua sumbu."""
    u = y.reshape(shape)
    return -(a * turunan(u, h, a, 0) + b * turunan(u, h, b, 1)).ravel()

def gauss(X, Y, x0, y0, s0):
    """Gauss periodik pada [0, 1)^2 dengan simpangan baku s0."""
    dx = (X - x0 + 0.5) % 1 - 0.5
    dy = (Y - y0 + 0.5) % 1 - 0.5
    return np.exp(-(dx**2 + dy**2) / (2 * s0**2))

def grid(N):
    """Grid periodik x_i = i h, y_k = k h pada [0, 1)^2."""
    x = np.arange(N) / N
    return *np.meshgrid(x, x, indexing="ij"), 1.0 / N

skema = {"upwind 1": upwind1, "upwind 3": upwind3,
         "sentral 4": sentral4}
opsi = dict(method="DOP853", rtol=1e-8, atol=1e-10)
a, b, t_akhir, s0 = 1.0, 0.5, 2.0, 0.08
print("satu periode, (a, b) = (1, 0.5), t = 2: galat maksimum")
print("  skema       N=32      N=64      N=128     N=256    orde")
simpan = {}
for nama, turunan in skema.items():
    e = []
    for N in (32, 64, 128, 256):
        X, Y, h = grid(N)
        u0 = gauss(X, Y, 0.5, 0.5, s0)
        sol = solve_ivp(f, (0, t_akhir), u0.ravel(),
                        t_eval=[t_akhir],
                        args=(X.shape, h, a, b, turunan), **opsi)
        u = sol.y[:, -1].reshape(X.shape)
        e.append(np.abs(u - u0).max())
        simpan[nama, N] = u
    print(f"  {nama:9s} " + " ".join(f"{v:.3e}" for v in e)
          + f"  {np.log2(e[2] / e[3]):.2f}")

def ragam(u, X, Y, h, arah):
    """Ragam (variance) sebaran u sepanjang vektor satuan arah."""
    s = arah[0] * X + arah[1] * Y
    massa = u.sum()
    rata = (s * u).sum() / massa
    return ((s - rata)**2 * u).sum() / massa

print("difusi numerik upwind 1, kecepatan 1, N = 128, t = 0.25")
print("  sudut  searah: ukur    rumus    silang: ukur    rumus")
N, t1, s1 = 128, 0.25, 0.03
X, Y, h = grid(N)
u0 = gauss(X, Y, 0.35, 0.35, s1)
sebaran = {}
for sudut in (0.0, 22.5, 45.0):
    th = np.radians(sudut)
    c, s = np.cos(th), np.sin(th)
    sol = solve_ivp(f, (0, t1), u0.ravel(), t_eval=[t1],
                    args=(X.shape, h, c, s, upwind1), **opsi)
    u = sol.y[:, -1].reshape(X.shape)
    sebaran[sudut] = u
    ukur = [(ragam(u, X, Y, h, v) - ragam(u0, X, Y, h, v)) / (2 * t1)
            for v in ((c, s), (-s, c))]
    rumus = [0.5 * h * (abs(c)**3 + abs(s)**3),
             0.5 * h * abs(c * s) * (abs(c) + abs(s))]
    print(f"  {sudut:5.1f}   {ukur[0]:.4e}  {rumus[0]:.4e}   "
          f"{ukur[1]:.4e}  {rumus[1]:.4e}")

print("Euler maju, upwind 1, derau awal, 400 langkah: max |u|")
N = 32
X, Y, h = grid(N)
derau = np.random.default_rng(0).uniform(-1, 1, X.size)
for a1, b1 in ((1.0, 0.0), (1.0, 0.5), (1.0, 1.0)):
    hasil = []
    for nu in (0.98, 1.05):
        dt = nu * h / (abs(a1) + abs(b1))
        y = derau.copy()
        for _ in range(400):
            y = y + dt * f(0, y, X.shape, h, a1, b1, upwind1)
        hasil.append(np.abs(y).max())
    print(f"  (a, b) = ({a1:g}, {b1:g}): nu = 0.98 -> "
          f"{hasil[0]:.2e},  nu = 1.05 -> {hasil[1]:.2e}")

fig, axs = plt.subplots(2, 3, figsize=(4.843, 3.3))
X, Y, h = grid(64)
for ax, nama in zip(axs[0], skema):
    pc = ax.pcolormesh(X, Y, simpan[nama, 64], cmap="viridis",
                       vmin=0, vmax=1, shading="gouraud",
                       rasterized=True)
    ax.contour(X, Y, gauss(X, Y, 0.5, 0.5, s0), [0.1, 0.5, 0.9],
               colors="w", linewidths=0.5)
    ax.set_title(nama.replace("sentral", "central"))
fig.colorbar(pc, ax=axs[0], shrink=0.85, pad=0.02)
X, Y, h = grid(128)
for ax, (sudut, u) in zip(axs[1], sebaran.items()):
    th = np.radians(sudut)
    eksak = gauss(X, Y, 0.35 + t1 * np.cos(th),
                  0.35 + t1 * np.sin(th), s1)
    ax.contour(X, Y, eksak, [0.1, 0.5], colors="0.6",
               linewidths=0.8)
    ax.contour(X, Y, u / u.max(), [0.1, 0.5], colors="C3",
               linewidths=0.8)
    ax.annotate("", (0.35 + 0.13 * np.cos(th),
                     0.35 + 0.13 * np.sin(th)), (0.35, 0.35),
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set(xlim=(0.3, 0.8), ylim=(0.2, 0.7),
           title=rf"$\theta={sudut:g}^\circ$")
for ax in axs.flat:
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig("../gambar/bab17_miring.pdf")
