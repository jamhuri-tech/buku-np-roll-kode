import os
import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import TwoSlopeNorm

def lap_n(u, h):
    """Laplacian 5 titik, terisolasi (cermin titik) di keempat sisi."""
    xm = np.roll(u, 1, axis=0)
    xp = np.roll(u, -1, axis=0)
    ym = np.roll(u, 1, axis=1)
    yp = np.roll(u, -1, axis=1)
    xm[0, :] = u[1, :]
    xp[-1, :] = u[-2, :]
    ym[:, 0] = u[:, 1]
    yp[:, -1] = u[:, -2]
    return (xm + xp + ym + yp - 4 * u) / h**2

def f(t, v, shape, h, D):
    """u_t = D lap u pada vektor v = ravel(u)."""
    return D * lap_n(v.reshape(shape), h).ravel()

def pola_5titik(nx, ny):
    """jac_sparsity Laplacian 5 titik (blok tridiagonal)."""
    T = lambda n: sparse.diags([1, 1, 1], [-1, 0, 1], shape=(n, n))
    return (sparse.kron(T(nx), sparse.eye(ny))
            + sparse.kron(sparse.eye(nx), T(ny)))

def eksak(X, Y, t, D, kutub, s2):
    """Kernel panas di bidang + bayangan cermin terhadap x, y = +-1."""
    u = 0.0
    for a, x0, y0 in kutub:
        for xb in (x0, -2 - x0, 2 - x0):
            for yb in (y0, -2 - y0, 2 - y0):
                r2 = (X - xb)**2 + (Y - yb)**2
                u = u + a * s2 / (s2 + 4 * D * t) \
                    * np.exp(-r2 / (s2 + 4 * D * t))
    return u

N, D, s2 = 80, 0.02, 0.02
kutub = [(1.0, -0.35, 0.1), (-0.8, 0.35, -0.15)]
x = np.linspace(-1, 1, N + 1)
h = x[1] - x[0]
X, Y = np.meshgrid(x, x, indexing="ij")
t_akhir = 2.0
t = np.linspace(0, t_akhir, 41)
s = solve_ivp(f, (0, t_akhir), eksak(X, Y, 0, D, kutub, s2).ravel(),
              method="BDF", t_eval=t, rtol=1e-6, atol=1e-9,
              args=(X.shape, h, D),
              jac_sparsity=pola_5titik(N + 1, N + 1))
U = s.y.T.reshape(-1, N + 1, N + 1)          # U[n] = u pada t[n]
e = max(np.abs(U[n] - eksak(X, Y, t[n], D, kutub, s2)).max()
        for n in range(t.size))
w = np.trapezoid(np.trapezoid(U, dx=h, axis=2), dx=h, axis=1)
print(f"m = {X.size}, nfev = {s.nfev}, galat maks = {e:.1e}")
print(f"massa: awal {w[0]:.6f}, akhir {w[-1]:.6f}")
print(f"min/maks u(t=0)  : {U[0].min():.3f} / {U[0].max():.3f}")
print(f"min/maks u(t=2)  : {U[-1].min():.3f} / {U[-1].max():.3f}")

n1 = 10                                         # t = 0.5
batas = np.abs(U[n1]).max()
norma = TwoSlopeNorm(0, -batas, batas)
fig = plt.figure(figsize=(4.843, 4.1))
ax1 = fig.add_subplot(2, 2, 1)
pc = ax1.pcolormesh(X, Y, U[n1], cmap="RdBu_r", norm=norma,
                    shading="gouraud", rasterized=True)
fig.colorbar(pc, ax=ax1, shrink=0.85)
ax1.set_title(r"(a) \texttt{pcolormesh}, $t=0.5$")
ax2 = fig.add_subplot(2, 2, 2)
cs = ax2.contour(X, Y, U[n1], levels=np.arange(-0.25, 0.31, 0.05),
                 colors="k", linewidths=0.6)
ax2.clabel(cs, cs.levels[::2], fontsize=5.5, fmt="%.2f")
ax2.set_title(r"(b) \texttt{contour}, $t=0.5$")
for ax in (ax1, ax2):
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
ax3 = fig.add_subplot(2, 2, 3, projection="3d")
ax3.plot_surface(X, Y, U[n1], cmap="RdBu_r", norm=norma,
                 rstride=2, cstride=2, linewidth=0, rasterized=True)
ax3.view_init(elev=30, azim=-60)
ax3.set_xlabel("$x$", labelpad=-8)
ax3.set_ylabel("$y$", labelpad=-8)
ax3.tick_params(labelsize=6, pad=-3)
ax3.set_title(r"(c) \texttt{plot\_surface}")
ax4 = fig.add_subplot(2, 2, 4)
j0 = N // 2                                     # irisan y = 0
for n, warna in [(0, "C0"), (10, "C1"), (40, "C2")]:
    ax4.plot(x, U[n][:, j0], warna, label=f"$t={t[n]:.1f}$")
    ax4.plot(x[::4], eksak(x[::4], 0.0, t[n], D, kutub, s2), "k.",
             ms=2)
ax4.set_xlabel("$x$")
ax4.set_ylabel("$u(x,0,t)$")
ax4.set_title("(d) irisan $y=0$")
ax4.legend(fontsize=6.5)
fig.savefig("../gambar/bab15_visual.pdf")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.75))
for ax, (cmap, nrm, judul) in zip(axs, [
        ("viridis", None, r"\texttt{viridis}"),
        ("jet", None, r"\texttt{jet}"),
        ("RdBu_r", norma, r"\texttt{RdBu\_r}, nol di tengah")]):
    pc = ax.pcolormesh(X, Y, U[n1], cmap=cmap, norm=nrm,
                       shading="gouraud", rasterized=True)
    fig.colorbar(pc, ax=ax, shrink=0.8, ticks=[-0.2, 0, 0.2])
    ax.set_title(judul)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig("../gambar/bab15_colormap.pdf")

pilih = [0, 4, 12, 40]
fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.45))
for ax, n in zip(axs, pilih):
    pc = ax.pcolormesh(X, Y, U[n], cmap="RdBu_r",
                       norm=TwoSlopeNorm(0, -1, 1), shading="gouraud",
                       rasterized=True)
    ax.set_title(f"$t={t[n]:.1f}$")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(pc, ax=axs, shrink=0.8)
fig.savefig("../gambar/bab15_bingkai.pdf")

os.makedirs("../animasi", exist_ok=True)
with plt.rc_context({"text.usetex": False}):
    fig, ax = plt.subplots(figsize=(3, 3))
    pc = ax.pcolormesh(X, Y, U[0], cmap="RdBu_r", shading="gouraud",
                       norm=TwoSlopeNorm(0, -1, 1))
    ax.set_aspect("equal")
    judul = ax.set_title("")

    def gambar(n):
        pc.set_array(U[n].ravel())
        judul.set_text(f"t = {t[n]:.2f}")
        return pc, judul

    anim = FuncAnimation(fig, gambar, frames=t.size, blit=False)
    anim.save("../animasi/bab15_dua_kutub.gif",
              writer=PillowWriter(fps=10), dpi=80)
print("animasi: animasi/bab15_dua_kutub.gif,", t.size, "bingkai")
