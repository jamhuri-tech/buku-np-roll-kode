import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# Pelat 0 <= x, y <= 1. Kiri: Dirichlet u = 0. Kanan: terisolasi.
# Bawah: terisolasi. Atas: Robin -u_y = beta (u - u_inf).
D, beta, u_inf = 1.0, 1.0, 0.0

def buat_grid(n):
    """x_1..x_n (Dirichlet kiri dibuang), y_0..y_n (semua disimpan)."""
    h = 1.0 / n
    x = np.arange(1, n + 1) * h
    y = np.arange(n + 1) * h
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X, Y, h

def f(t, v, shape, dx, dy, D, beta, u_inf):
    """u_t = D lap u dengan koreksi batas di keempat sisi."""
    u = v.reshape(shape)
    xm = np.roll(u, 1, axis=0)
    xp = np.roll(u, -1, axis=0)
    ym = np.roll(u, 1, axis=1)
    yp = np.roll(u, -1, axis=1)
    xm[0, :] = 0.0                                    # kiri: Dirichlet
    xp[-1, :] = u[-2, :]                              # kanan: Neumann
    ym[:, 0] = u[:, 1]                                # bawah: Neumann
    yp[:, -1] = u[:, -2] - 2 * dy * beta * (u[:, -1] - u_inf)  # Robin
    lap = (xp - 2 * u + xm) / dx**2 + (yp - 2 * u + ym) / dy**2
    return (D * lap).ravel()

def nu(beta, m):
    """Akar ke-m (m = 1, 2, ...) dari nu tan(nu) = beta."""
    g = lambda s: s * np.sin(s) - beta * np.cos(s)
    return brentq(g, (m - 1) * np.pi + 1e-12, (m - 1) * np.pi + np.pi / 2)

def eksak(X, Y, t, D, beta):
    """Jumlah dua mode sin((m-1/2) pi x) cos(nu_m y)."""
    u = 0.0
    for m in [1, 2]:
        k, q = (m - 0.5) * np.pi, nu(beta, m)
        u = u + (np.sin(k * X) * np.cos(q * Y)
                 * np.exp(-D * (k**2 + q**2) * t))
    return u

print(f"nu_1 = {nu(beta, 1):.6f}, nu_2 = {nu(beta, 2):.6f}")
print("  n   unknown  nfev  galat t=0.05  galat t=0.2  orde (t=0.2)")
e_lama = None
for n in [10, 20, 40]:
    X, Y, h = buat_grid(n)
    s = solve_ivp(f, (0, 0.2), eksak(X, Y, 0, D, beta).ravel(),
                  method="BDF", t_eval=[0.05, 0.2], rtol=1e-8,
                  atol=1e-10, args=(X.shape, h, h, D, beta, u_inf))
    e = [np.abs(s.y[:, k].reshape(X.shape)
                - eksak(X, Y, t, D, beta)).max()
         for k, t in enumerate(s.t)]
    orde = f"{np.log2(e_lama / e[1]):.2f}" if e_lama else "-"
    print(f"{n:3d}   {X.size:5d}  {s.nfev:4d}   {e[0]:.3e}    "
          f"{e[1]:.3e}    {orde}")
    e_lama = e[1]

# Gambar dari grid n = 40, t = 0.05
U = s.y[:, 0].reshape(X.shape)
E = U - eksak(X, Y, 0.05, D, beta)
xb = np.concatenate([[0.0], X[:, 0]])          # tambahkan sisi kiri
Ub = np.vstack([np.zeros((1, Y.shape[1])), U])
Eb = np.vstack([np.zeros((1, Y.shape[1])), E])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.843, 2.25))
pc = ax1.pcolormesh(xb, Y[0], Ub.T, shading="auto", rasterized=True)
ax1.contour(xb, Y[0], Ub.T, levels=8, colors="w", linewidths=0.4)
fig.colorbar(pc, ax=ax1, label="$u$")
pe = ax2.pcolormesh(xb, Y[0], Eb.T, shading="auto", cmap="RdBu_r",
                    vmin=-np.abs(E).max(), vmax=np.abs(E).max(),
                    rasterized=True)
cb = fig.colorbar(pe, ax=ax2, label="galat")
cb.formatter.set_powerlimits((0, 0))
for ax in (ax1, ax2):
    ax.set(xlabel="$x$", ylabel="$y$", aspect="equal")
fig.savefig("../gambar/bab04_campuran2d.pdf")
