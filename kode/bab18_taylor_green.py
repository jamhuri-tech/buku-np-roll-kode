import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import LinearOperator, cg
import matplotlib.pyplot as plt

def grad2(u, dx, dy):
    """Gradien central difference 2D periodik: (u_x, u_y)."""
    gx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
    gy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)
    return gx, gy

def lap2(u, dx, dy):
    """Laplacian 5 titik 2D periodik."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def psi_cg(w, h, rtol=1e-10):
    """Selesaikan -lap2(psi) = w dengan cg; rata-rata psi nol."""
    A = LinearOperator((w.size, w.size), dtype=float, matvec=lambda v:
                       -lap2(v.reshape(w.shape), h, h).ravel())
    b = (w - w.mean()).ravel()
    psi, info = cg(A, b, rtol=rtol, atol=0.0)
    if info != 0:
        raise RuntimeError(f"cg tidak konvergen, info = {info}")
    return (psi - psi.mean()).reshape(w.shape)

def f(t, y, shape, h, nu, a0, b0, sumber, tanda):
    """w_t = -a w_x - b w_y + nu lap w + s, (a0, b0) aliran rata-rata.

    tanda = 1 benar; tanda = -1 sengaja membalik a - a0 dan b - b0.
    """
    w = y.reshape(shape)
    px, py = grad2(psi_cg(w, h), h, h)
    a, b = a0 + tanda * py, b0 - tanda * px
    wx, wy = grad2(w, h, h)
    return (-a * wx - b * wy + nu * lap2(w, h, h) + sumber(t)).ravel()

def jalankan(N, nu, a0, b0, eksak, sumber, t_akhir, tanda=1):
    """Hitung w(t_akhir) dan kembalikan bersama grid."""
    h = 2 * np.pi / N
    x = np.arange(N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    sol = solve_ivp(f, (0, t_akhir), eksak(X, Y, 0.0).ravel(),
                    method="DOP853", t_eval=[t_akhir], rtol=1e-9,
                    atol=1e-11, args=(X.shape, h, nu, a0, b0,
                                      lambda t: sumber(X, Y, t), tanda))
    return X, Y, h, sol.y[:, -1].reshape(X.shape)

def taylor_green(nu, a0, b0, sigma=2.0):
    """w = 2 cos(x - a0 t) cos(y - b0 t) exp(-nu sigma t)."""
    return lambda X, Y, t: (2 * np.cos(X - a0 * t) * np.cos(Y - b0 * t)
                            * np.exp(-nu * sigma * t))

def manufaktur(nu):
    """psi = cos t sin x sin y + cos(2x) / 2: w dan sumber s."""
    def w(X, Y, t):
        return (2 * np.cos(t) * np.sin(X) * np.sin(Y)
                + 2 * np.cos(2 * X))

    def s(X, Y, t):
        p1 = np.sin(X) * np.sin(Y)
        return (-2 * np.sin(t) * p1 + 4 * nu * np.cos(t) * p1
                + 8 * nu * np.cos(2 * X)
                - 2 * np.cos(t) * np.sin(X) * np.sin(2 * X) * np.cos(Y))

    return w, s

nu, t_akhir = 0.05, 2.0
nol = lambda X, Y, t: 0.0
w_mms, s_mms = manufaktur(nu)
kasus = {"diam": (0.0, 0.0, taylor_green(nu, 0.0, 0.0), nol),
         "bergerak": (1.0, 0.5, taylor_green(nu, 1.0, 0.5), nol),
         "manufaktur": (0.0, 0.0, w_mms, s_mms)}
galat = {}
for nama, (a0, b0, eksak, sumber) in kasus.items():
    print(f"{nama}: a0 = {a0}, b0 = {b0}")
    print("    N   galat maks  orde   thd sistem PDB   tanda salah")
    galat[nama] = []
    for N in (16, 32, 64, 128):
        X, Y, h, w = jalankan(N, nu, a0, b0, eksak, sumber, t_akhir)
        e = np.abs(w - eksak(X, Y, t_akhir)).max()
        galat[nama].append(e)
        g = galat[nama]
        orde = f"{np.log2(g[-2] / e):.2f}" if len(g) > 1 else "    "
        pdb = " " * 7
        if nama != "manufaktur":
            c = np.sin(h) / h
            semi = taylor_green(nu, a0 * c, b0 * c,
                                8 / h**2 * np.sin(h / 2)**2)
            pdb = f"{np.abs(w - semi(X, Y, t_akhir)).max():.1e}"
        salah = " " * 7
        if N <= 64:
            v = jalankan(N, nu, a0, b0, eksak, sumber, t_akhir, -1)[3]
            salah = f"{np.abs(v - eksak(X, Y, t_akhir)).max():.2e}"
        print(f"  {N:3d}   {e:.3e}   {orde}   {pdb:>14s}   "
              f"{salah:>11s}")

a0, b0, eksak, sumber = kasus["bergerak"]
X, Y, h, w = jalankan(64, nu, a0, b0, eksak, sumber, t_akhir)
w0 = eksak(X, Y, 0.0)
fig, axs = plt.subplots(1, 3, figsize=(4.843, 2.3))
for ax, v, judul in ((axs[0], w0, "$t=0$"), (axs[1], w, "$t=2$")):
    pc = ax.pcolormesh(X, Y, v, cmap="RdBu_r", vmin=-2, vmax=2,
                       shading="nearest", rasterized=True)
    ax.contour(X, Y, psi_cg(v, h), [-0.8, -0.5, -0.2, 0.2, 0.5, 0.8],
               colors="k", linewidths=0.5, linestyles="solid")
    ax.set(aspect="equal", xlabel="$x$", title=judul)
axs[0].set_ylabel("$y$")
fig.colorbar(pc, ax=axs[:2], shrink=0.75, location="bottom",
             label=r"$\omega$")
ns = np.array([16, 32, 64, 128])
for (nama, e), g in zip(galat.items(), ("o-", "s-", "^-")):
    axs[2].loglog(ns, e, g, ms=3, label=nama)
axs[2].loglog(ns, 40.0 / ns**2, "k--", lw=0.7, label="orde 2")
axs[2].set(xlabel="$N$", title="galat maksimum", xticks=ns,
           xticklabels=ns, ylim=(1e-8, 0.5),
           yticks=[1e-4, 1e-3, 1e-2, 1e-1])
axs[2].minorticks_off()
axs[2].legend(loc="lower left")
fig.savefig("../gambar/bab18_taylor_green.pdf")
