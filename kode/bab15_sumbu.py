import numpy as np
import matplotlib.pyplot as plt

Lx, Ly, Nx, Ny = 2.0, 1.0, 80, 40
x = np.linspace(0, Lx, Nx + 1)
y = np.linspace(0, Ly, Ny + 1)
X, Y = np.meshgrid(x, y, indexing="ij")
u = np.exp(-((X - 1.5)**2 + (Y - 0.3)**2) / 0.08) + 0.3 * X
print("x.shape =", x.shape, " y.shape =", y.shape)
print("X.shape =", X.shape, " u.shape =", u.shape)
print("u[60, 12] =", u[60, 12], "= u(1.5, 0.3) =", 1.0 + 0.3 * 1.5)
Xs, Ys = np.meshgrid(x, y)                    # bawaan: indexing="xy"
print("meshgrid bawaan: X.shape =", Xs.shape)

dx, dy = x[1] - x[0], y[1] - y[0]
ux = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
uy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)
ux_eksak = -2 * (X - 1.5) / 0.08 * (u - 0.3 * X) + 0.3
uy_eksak = -2 * (Y - 0.3) / 0.08 * (u - 0.3 * X)
d = (slice(1, -1), slice(1, -1))               # titik dalam saja
print(f"axis=0 vs u_x: {np.abs(ux - ux_eksak)[d].max():.2e}")
print(f"axis=0 vs u_y: {np.abs(ux - uy_eksak)[d].max():.2e}")
print(f"axis=1 vs u_y: {np.abs(uy - uy_eksak)[d].max():.2e}")

try:
    plt.pcolormesh(x, y, u)
except TypeError:
    print("pcolormesh(x, y, u): TypeError, bentuk tidak cocok")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.6))
kw = dict(vmin=0, vmax=1.6, cmap="viridis")
axs[0].pcolormesh(X, Y, u, shading="nearest", rasterized=True, **kw)
axs[0].set_title(r"(a) \texttt{pcolormesh(X, Y, u)}")
axs[1].imshow(u, **kw)
axs[1].set_title(r"(b) \texttt{imshow(u)}")
axs[2].imshow(u.T, origin="lower", extent=(0, Lx, 0, Ly), **kw)
axs[2].set_title(r"(c) \texttt{imshow(u.T, ...)}")
for ax in axs[[0, 2]]:
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
axs[1].set_xlabel(r"indeks kolom $k$")
axs[1].set_ylabel(r"indeks baris $i$")
fig.savefig("../gambar/bab15_sumbu.pdf")
