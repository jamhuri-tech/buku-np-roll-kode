import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def uxxx(u, dx):
    """Turunan ketiga central difference orde 2, periodik."""
    return (np.roll(u, -2) - 2 * np.roll(u, -1)
            + 2 * np.roll(u, 1) - np.roll(u, 2)) / (2 * dx**3)

def f(t, u, dx):
    """KdV u_t = -6 u u_x - u_xxx; u u_x bentuk Zabusky--Kruskal."""
    rata = (np.roll(u, -1) + u + np.roll(u, 1)) / 3
    return -6 * rata * ux(u, dx) - uxxx(u, dx)

def dua_soliton(x, t, k1, k2, x1, x2):
    """Solusi dua soliton u = 2 (ln tau)_xx di garis bilangan."""
    e1 = np.exp(k1 * (x - k1**2 * t - x1))
    e2 = np.exp(k2 * (x - k2**2 * t - x2))
    a12 = ((k1 - k2) / (k1 + k2))**2
    tau = 1 + e1 + e2 + a12 * e1 * e2
    tx = k1 * e1 + k2 * e2 + (k1 + k2) * a12 * e1 * e2
    txx = k1**2 * e1 + k2**2 * e2 + (k1 + k2)**2 * a12 * e1 * e2
    return 2 * (tau * txx - tx**2) / tau**2

def puncak(x, u, dx):
    """Letak puncak lewat parabola melalui tiga titik di sekitar max."""
    j = np.argmax(u)
    a, b, c = u[j - 1], u[j], u[j + 1]
    return x[j] + 0.5 * dx * (a - c) / (a - 2 * b + c)

L, k1, k2, x1, x2, t_akhir = 80.0, 2.0, 1.0, 10.0, 25.0, 12.0
geser1 = 2 / k1 * np.log((k1 + k2) / (k1 - k2))
geser2 = 2 / k2 * np.log((k1 + k2) / (k1 - k2))
print(f"pergeseran fase teori: cepat +{geser1:.4f}, lambat -{geser2:.4f}")
opsi = dict(method="DOP853", rtol=1e-9, atol=1e-11)
print("    N   galat maks   geser cepat   geser lambat     nfev")
for N in (400, 800):
    dx = L / N
    x = np.arange(N) * dx
    awal = [dua_soliton(x, 0, k1, k2, x1, x2),
            0.5 * k1**2 / np.cosh(0.5 * k1 * (x - x1))**2,
            0.5 * k2**2 / np.cosh(0.5 * k2 * (x - x2 - geser2))**2]
    akhir = [solve_ivp(f, (0, t_akhir), w, args=(dx,), **opsi)
             for w in awal]
    u = akhir[0].y[:, -1]
    galat = np.abs(u - dua_soliton(x, t_akhir, k1, k2, x1, x2)).max()
    pc = puncak(x, u, dx)
    jauh = np.abs(x - pc) > 8
    g1 = pc - puncak(x, akhir[1].y[:, -1], dx)
    g2 = (puncak(x[jauh], u[jauh], dx)
          - puncak(x, akhir[2].y[:, -1], dx))
    print(f"  {N:3d}   {galat:.3e}     {g1:+.4f}       {g2:+.4f}"
          f"     {akhir[0].nfev:6d}")

t_eval = np.linspace(0, t_akhir, 241)
sol = solve_ivp(f, (0, t_akhir), awal[0], args=(dx,), t_eval=t_eval,
                **opsi)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.4))
pc = axs[0].pcolormesh(x, t_eval, sol.y.T, shading="auto",
                       cmap="magma_r", rasterized=True)
fig.colorbar(pc, ax=axs[0], label="$u$")
ta = np.array([0, t_akhir])
for xa, k in ((x1, k1), (x1 + geser1, k1), (x2 + geser2, k2), (x2, k2)):
    axs[0].plot(xa + k**2 * ta, ta, "--", color="0.5", lw=0.5)
axs[0].set(xlabel="$x$", ylabel="$t$", xlim=(0, 70))
for k, t in enumerate((0, 6, 12)):
    i = np.searchsorted(t_eval, t)
    axs[1].plot(x, sol.y[:, i] + 1.2 * k, lw=0.8, color=f"C{k}",
                label=f"$t={t}$")
    axs[1].plot(x[::6], dua_soliton(x[::6], t, k1, k2, x1, x2)
                + 1.2 * k, "k.", ms=1.0)
axs[1].set(xlabel="$x$", ylabel="$u$ (digeser)", xlim=(0, 70))
axs[1].legend(loc="upper left")
fig.savefig("../gambar/bab10_kdv_dua.pdf")
