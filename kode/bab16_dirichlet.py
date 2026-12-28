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

def eksak(X, Y, t, D, n_suku=60):
    """Solusi deret: tunak dikurangi mode sin(pi x) sin(n pi y)."""
    us = np.sin(np.pi * X) * np.sinh(np.pi * Y) / np.sinh(np.pi)
    for n in range(1, n_suku + 1):
        c = 2 * n * (-1)**(n + 1) / (np.pi * (1 + n**2))
        lam = D * np.pi**2 * (1 + n**2)
        us = us - c * np.sin(np.pi * X) * np.sin(n * np.pi * Y) \
            * np.exp(-lam * t)
    return us

D = 1.0
atas = lambda x, y: np.sin(np.pi * x)             # u(x, 1) = sin(pi x)
bc = (("D", 0.0), ("D", 0.0), ("D", 0.0), ("D", atas))
geseran = [(1, 0), (-1, 0), (1, 1), (-1, 1)]
t_simpan = [0.01, 0.05, 0.2, 2.0]
print("  N   nfev  njev  galat t=0.05  galat t=2  orde")
hasil = {}
for N in [16, 32, 64, 128]:
    h = 1.0 / N
    x = y = np.arange(1, N) * h                   # titik dalam saja
    X, Y = np.meshgrid(x, y, indexing="ij")
    s = solve_ivp(f, (0, t_simpan[-1]), np.zeros(X.size),
                  method="BDF", t_eval=t_simpan, rtol=1e-8,
                  atol=1e-10, args=(X.shape, x, y, bc, D),
                  jac_sparsity=pola_roll(X.shape, geseran, False))
    e = [np.abs(s.y[:, j].reshape(X.shape) - eksak(X, Y, t, D)).max()
         for j, t in enumerate(t_simpan)]
    lama = hasil.get(N // 2)
    orde = f"{np.log2(lama[1][3] / e[3]):.2f}" if lama else "  -"
    hasil[N] = (s, e, X, Y)
    print(f"{N:3d}  {s.nfev:5d}  {s.njev:3d}   {e[1]:.3e}   "
          f"{e[3]:.3e}  {orde}")

s, e, X, Y = hasil[64]
us = s.y[:, -1]                    # tunak diskret (t = 2)
tt = np.linspace(0.02, 1.0, 50)            # selang 0.02
s2 = solve_ivp(f, (0, 1.0), np.zeros(X.size), method="BDF",
               t_eval=tt, rtol=1e-10, atol=1e-12,
               args=(X.shape, X[:, 0], Y[0], bc, D),
               jac_sparsity=pola_roll(X.shape, geseran, False))
jarak = np.abs(s2.y - us[:, None]).max(axis=0)
laju = -np.polyfit(tt[5:30], np.log(jarak[5:30]), 1)[0]
h = X[1, 0] - X[0, 0]
lam_h = D * 4 * (np.sin(np.pi * h / 2)**2 * 2) / h**2
print(f"laju menuju tunak: terukur {laju:.4f}, 2 pi^2 D = "
      f"{2 * np.pi**2 * D:.4f}, diskret {lam_h:.4f}")

fig, axs = plt.subplots(1, 5, figsize=(4.843, 1.45),
                        width_ratios=[1, 1, 1, 1, 1.35])
for ax, j in zip(axs[:4], range(4)):
    u = s.y[:, j].reshape(X.shape)
    pc = ax.pcolormesh(X, Y, u, cmap="magma", vmin=0, vmax=1,
                       shading="gouraud", rasterized=True)
    ax.contour(X, Y, u, [0.1, 0.3, 0.5, 0.7], colors="w",
               linewidths=0.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"$t={t_simpan[j]:g}$")
fig.colorbar(pc, ax=axs[:4], shrink=0.7, pad=0.02)
axs[4].semilogy(tt, jarak, "k-", lw=0.8, label="terukur")
axs[4].semilogy(tt, jarak[20] * np.exp(-2 * np.pi**2 * (tt - tt[20])),
                "C1--", lw=0.8, label=r"$e^{-2\pi^2t}$")
axs[4].set_xlabel("$t$")
axs[4].set_title(r"$\max|u-u_{\mathrm{s}}|$")
axs[4].legend(fontsize=6)
fig.savefig("../gambar/bab16_dirichlet.pdf")
