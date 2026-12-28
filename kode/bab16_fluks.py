import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def geser_2d(u, s, axis, sisi, xs, ys, h):
    """np.roll(u, s, axis), lalu koreksi tepi yang datang dari batas.

    sisi: ("P", None) periodik; ("D", g) nilai u; ("N", p) turunan
    arah +x atau +y; ("R", (beta, u_inf)) dengan -u_n = beta (u -
    u_inf). g dan p: bilangan atau fungsi g(x, y). xs, ys: koordinat
    entri u. s = 1 tetangga minus (kiri, bawah), s = -1 tetangga plus.
    """
    v = np.roll(u, s, axis=axis)
    jenis, data = sisi
    if jenis == "P":
        return v
    tepi, cermin = (0, 1) if s == 1 else (-1, -2)
    w, u0 = np.moveaxis(v, axis, 0), np.moveaxis(u, axis, 0)
    c = (xs, ys)[axis]
    letak = c[tepi] - s * h if jenis == "D" else c[tepi]
    xb, yb = (letak, ys) if axis == 0 else (xs, letak)
    nilai = data(xb, yb) if callable(data) else data
    if jenis == "D":
        w[tepi] = nilai
    elif jenis == "N":
        w[tepi] = u0[cermin] - s * 2 * h * nilai
    else:
        beta, u_inf = data
        w[tepi] = u0[cermin] - 2 * h * beta * (u0[tepi] - u_inf)
    return v

def koreksi_batas_2d(u, x, y, bc):
    """Tetangga xm, xp, ym, yp dengan koreksi keempat sisi.

    bc = (kiri, kanan, bawah, atas); x, y: koordinat titik disimpan.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (geser_2d(u, 1, 0, bc[0], x, y, dx),
            geser_2d(u, -1, 0, bc[1], x, y, dx),
            geser_2d(u, 1, 1, bc[2], x, y, dy),
            geser_2d(u, -1, 1, bc[3], x, y, dy))

def lap5_bc(u, x, y, bc):
    """Laplacian 5 titik dengan kondisi batas bc."""
    xm, xp, ym, yp = koreksi_batas_2d(u, x, y, bc)
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (xm - 2 * u + xp) / dx**2 + (ym - 2 * u + yp) / dy**2

def matriks_geser(kol):
    """Matriks sparse G: (G @ v)[r] = v[kol.flat[r]]; kol < 0 -> 0."""
    k = np.ravel(kol)
    r = np.arange(k.size)
    sah = k >= 0
    return sparse.csr_matrix((np.ones(sah.sum()), (r[sah], k[sah])),
                             shape=(k.size, k.size))

def pola_roll(shape, geseran, periodik=True):
    """jac_sparsity dari daftar geseran (s, axis) np.roll di dalam f."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    J = sparse.identity(idx.size, format="csr")
    for s, axis in geseran:
        kol = np.roll(idx, s, axis=axis)
        if not periodik:
            asal = np.indices(shape)[axis] - s
            kol[(asal < 0) | (asal >= shape[axis])] = -1
        J = J + matriks_geser(kol)
    J.data[:] = 1.0
    return J

def f(t, v, shape, x, y, bc, D):
    """u_t = D lap u, v = ravel(u)."""
    return D * lap5_bc(v.reshape(shape), x, y, bc).ravel()

def trapesium(u, h):
    """Integral trapesium dua kali pada grid yang memuat batas."""
    return np.trapezoid(np.trapezoid(u, dx=h, axis=1), dx=h)

def kuasi_tunak(X, Y, q0, D):
    """w dengan D lap w = q0 dan fluks q(y) di kiri, rata-rata nol."""
    w = q0 / (2 * D) * (X - 1)**2 + q0 / (D * np.pi * np.sinh(np.pi)) \
        * np.cos(np.pi * Y) * np.cosh(np.pi * (1 - X))
    rata = q0 / (6 * D)                           # integral suku pertama
    return w - rata

D, q0, t_akhir = 1.0, 1.0, 3.0
q = lambda x, y: q0 * (1 + np.cos(np.pi * y))     # fluks masuk di kiri
bc = (("N", lambda x, y: -q(x, y) / D), ("N", 0.0),
      ("N", 0.0), ("N", 0.0))
geseran = [(1, 0), (-1, 0), (1, 1), (-1, 1)]
tt = np.linspace(0, t_akhir, 31)
print("  N   nfev  njev  maks |theta_h - q0 t|  galat w   orde")
hasil = {}
for N in [16, 32, 64, 128]:
    h = 1.0 / N
    x = y = np.arange(N + 1) * h                  # batas ikut disimpan
    X, Y = np.meshgrid(x, y, indexing="ij")
    s = solve_ivp(f, (0, t_akhir), np.zeros(X.size), method="BDF",
                  t_eval=tt, rtol=1e-8, atol=1e-10,
                  args=(X.shape, x, y, bc, D),
                  jac_sparsity=pola_roll(X.shape, geseran, False))
    u = s.y.T.reshape(-1, N + 1, N + 1)
    theta = np.array([trapesium(uj, h) for uj in u])
    neraca = np.abs(theta - q0 * tt).max()
    e = np.abs(u[-1] - q0 * t_akhir - kuasi_tunak(X, Y, q0, D)).max()
    lama = hasil.get(N // 2)
    orde = f"{np.log2(lama[0] / e):.2f}" if lama else "  -"
    hasil[N] = (e, u, X, Y)
    print(f"{N:3d}  {s.nfev:5d}  {s.njev:3d}   {neraca:.2e}"
          f"            {e:.2e}  {orde}")

e, u, X, Y = hasil[64]
w = u[-1] - q0 * t_akhir
ut = (u[-1] - u[-2]) / (tt[-1] - tt[-2])
print(f"N = 64, t = {t_akhir:g}: u_t antara {ut.min():.6f} dan "
      f"{ut.max():.6f}")
fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.75),
                        width_ratios=[1, 1, 1.2])
for ax, j in zip(axs[:2], [3, 30]):
    pc = ax.pcolormesh(X, Y, u[j], cmap="magma", shading="gouraud",
                       rasterized=True)
    ax.contour(X, Y, u[j], 8, colors="w", linewidths=0.4)
    fig.colorbar(pc, ax=ax, shrink=0.8, pad=0.03)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("$x$", labelpad=-6)
    ax.set_ylabel("$y$", labelpad=-6)
    ax.set_title(f"$u$, $t={tt[j]:g}$")
for k, gaya in [(0, "-"), (32, "--"), (64, ":")]:
    axs[2].plot(X[:, 0], w[:, k], "k" + gaya, lw=0.8,
                label=f"$y={Y[0, k]:g}$")
    axs[2].plot(X[::6, 0], kuasi_tunak(X, Y, q0, D)[::6, k], "C1o",
                ms=2)
axs[2].set_xlabel("$x$")
axs[2].set_title(r"$u-q_0t$ (garis), $w$ (titik)")
axs[2].legend(fontsize=6)
fig.savefig("../gambar/bab16_fluks.pdf")
