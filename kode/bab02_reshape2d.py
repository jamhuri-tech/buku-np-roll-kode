import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Grid periodik [0, 2*pi) x [0, 2*pi), indexing="ij"
N, D = 32, 0.1
h = 2 * np.pi / N
x = np.arange(N) * h
X, Y = np.meshgrid(x, x, indexing="ij")
U0 = np.sin(X) * np.sin(Y) + 0.5 * np.sin(3 * X) * np.cos(2 * Y)

def lap(u, h):
    """Laplacian 5 titik periodik: jumlah u_xx dan u_yy."""
    d2x = np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)
    d2y = np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)
    return (d2x + d2y) / h**2

def f(t, y, shape, h, D):
    """Ruas kanan: y 1D -> u 2D -> D lap u -> kembali 1D."""
    u = y.reshape(shape)
    return (D * lap(u, h)).ravel()

def laju(kx, ky, h):
    """Nilai eigen -lap diskret untuk mode sin/cos (kx, ky)."""
    return 4 / h**2 * (np.sin(kx * h / 2)**2 + np.sin(ky * h / 2)**2)

def semi_eksak(X, Y, t, h, D):
    """Solusi eksak sistem PDB (bukan PDP) untuk kondisi awal U0."""
    a = np.exp(-D * laju(1, 1, h) * t)
    b = np.exp(-D * laju(3, 2, h) * t)
    return (a * np.sin(X) * np.sin(Y)
            + 0.5 * b * np.sin(3 * X) * np.cos(2 * Y))

sol = solve_ivp(f, (0, 2), U0.ravel(), t_eval=[0, 2],
                args=(U0.shape, h, D), rtol=1e-8, atol=1e-10)
U2 = sol.y[:, -1].reshape(U0.shape)
print("y0.shape :", U0.ravel().shape, " sol.y.shape:", sol.y.shape)
galat = np.max(np.abs(U2 - semi_eksak(X, Y, 2, h, D)))
print(f"galat thd PDB eksak : {galat:.2e}")
pdp = (np.exp(-2 * D * 2) * np.sin(X) * np.sin(Y)
       + 0.5 * np.exp(-13 * D * 2) * np.sin(3 * X) * np.cos(2 * Y))
print(f"galat thd PDP eksak : {np.max(np.abs(U2 - pdp)):.2e}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.1), sharey=True)
for ax, U, judul in zip(axs, [U0, U2], ["$t=0$", "$t=2$"]):
    pc = ax.pcolormesh(X, Y, U, shading="auto", cmap="RdBu_r",
                       vmin=-1.2, vmax=1.2, rasterized=True)
    ax.contour(X, Y, U, levels=np.linspace(-1, 1, 9), colors="k",
               linewidths=0.4)
    ax.set(xlabel="$x$", title=judul, aspect="equal")
axs[0].set_ylabel("$y$")
fig.colorbar(pc, ax=axs, shrink=0.9, label="$u$")
fig.savefig("../gambar/bab02_reshape2d.pdf")
