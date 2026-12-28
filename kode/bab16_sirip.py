import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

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

def akar(beta, n_suku):
    """Akar nu tan(nu/2) = beta, satu di setiap (2n pi, 2n pi + pi)."""
    g = lambda nu: nu * np.sin(nu / 2) - beta * np.cos(nu / 2)
    return np.array([brentq(g, 2 * n * np.pi, (2 * n + 1) * np.pi)
                     for n in range(n_suku)])

def tunak(X, Y, nu, Lx):
    """Deret tunak: sum a_n cos(nu (y - 1/2)) cosh(nu (Lx - x))/..."""
    a = (2 * np.sin(nu / 2) / nu) / (0.5 + np.sin(nu) / (2 * nu))
    u = np.zeros_like(X)
    for an, nn in zip(a, nu):
        u += an * np.cos(nn * (Y - 0.5)) \
            * np.exp(-nn * X) * (1 + np.exp(-2 * nn * (Lx - X))) \
            / (1 + np.exp(-2 * nn * Lx))
    q = 2 * np.sum(a * np.cos(nu / 2) * np.tanh(nu * Lx) / nu)
    return u, q

D, beta, Lx, t_akhir = 1.0, 1.0, 2.0, 10.0
nu = akar(beta, 1000)
print("nu_0..2 =", np.round(nu[:3], 6))
bc = (("D", 1.0), ("N", 0.0), ("R", (beta, 0.0)), ("R", (beta, 0.0)))
geseran = [(1, 0), (-1, 0), (1, 1), (-1, 1)]
print("  N  nfev  galat     galat jauh  orde  jauh  q_h")
hasil = {}
for N in [8, 16, 32, 64, 128]:
    h = 1.0 / N
    x = np.arange(1, 2 * N + 1) * h               # kiri Dirichlet
    y = np.arange(N + 1) * h                      # Robin: batas disimpan
    X, Y = np.meshgrid(x, y, indexing="ij")
    s = solve_ivp(f, (0, t_akhir), np.zeros(X.size), method="BDF",
                  rtol=1e-8, atol=1e-10, args=(X.shape, x, y, bc, D),
                  jac_sparsity=pola_roll(X.shape, geseran, False))
    u = s.y[:, -1].reshape(X.shape)
    ue, q = tunak(X, Y, nu, Lx)
    e = np.abs(u - ue).max()
    jauh = np.minimum(np.hypot(X, Y), np.hypot(X, 1 - Y)) > 0.25
    e2 = np.abs(u - ue)[jauh].max()               # jauh dari sudut kiri
    tepi = np.r_[1.0, (u[:, 0] + u[:, -1]) / 2]   # u = 1 di x = 0
    q_h = 2 * D * beta * np.trapezoid(tepi, dx=h)
    lama = hasil.get(N // 2)
    orde = (f"{np.log2(lama[0] / e):.2f}  {np.log2(lama[1] / e2):.2f}"
            if lama else "  -     - ")
    hasil[N] = (e, e2, q_h, u, X, Y, ue)
    print(f"{N:3d}  {s.nfev:4d}  {e:.2e}  {e2:.2e}  {orde}  "
          f"{q_h:.6f}")
print(f"deret: q = {q:.6f}")
nu1d = np.sqrt(2 * beta)
print(f"model sirip 1D: q = {D * nu1d * np.tanh(nu1d * Lx):.6f}")

e, e2, q_h, u, X, Y, ue = hasil[32]
fig = plt.figure(figsize=(4.843, 2.9))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
ax = fig.add_subplot(gs[0, 0])
pc = ax.pcolormesh(X, Y, u, cmap="magma", vmin=0, vmax=1,
                   shading="gouraud", rasterized=True)
ax.contour(X, Y, u, np.arange(0.1, 1, 0.1), colors="w",
           linewidths=0.4)
fig.colorbar(pc, ax=ax, shrink=0.8, pad=0.03)
ax.set_title("$u$ tunak, $N=32$")
ax2 = fig.add_subplot(gs[1, 0])
pc = ax2.pcolormesh(X, Y, np.abs(u - ue), cmap="viridis",
                    norm=LogNorm(1e-6, 1e-2), shading="nearest",
                    rasterized=True)
fig.colorbar(pc, ax=ax2, shrink=0.8, pad=0.03)
ax2.set_title(r"$|u_h-u|$")
for a in (ax, ax2):
    a.set_aspect("equal")
    a.set_xticks([0, 1, 2])
    a.set_yticks([0, 1])
ax3 = fig.add_subplot(gs[:, 1])
xx = np.linspace(0, Lx, 200)
k = Y.shape[1] // 2
ax3.plot(np.r_[0, X[:, k]], np.r_[1, u[:, k]], "k-", lw=0.8,
         label="$u_h(x,1/2)$")
ax3.plot(np.r_[0, X[:, 0]], np.r_[1, u[:, 0]], "k--", lw=0.8,
         label="$u_h(x,0)$")
ax3.plot(xx, np.cosh(nu1d * (Lx - xx)) / np.cosh(nu1d * Lx), "C1:",
         lw=1, label="sirip 1D")
ax3.set_xlabel("$x$")
ax3.set_ylim(0, 1.02)
ax3.legend(fontsize=6)
fig.savefig("../gambar/bab16_sirip.pdf")
