import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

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

def diagonal_2d(u, x, y, bc):
    """Tetangga diagonal [xm ym, xm yp, xp ym, xp yp]: x dulu, lalu y."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    hasil = []
    for s, sisi in ((1, bc[0]), (-1, bc[1])):
        v = geser_2d(u, s, 0, sisi, x, y, dx)
        xs = x - s * dx                      # letak entri v pada x
        hasil += [geser_2d(v, 1, 1, bc[2], xs, y, dy),
                  geser_2d(v, -1, 1, bc[3], xs, y, dy)]
    return hasil

def lap5_bc(u, x, y, bc):
    """Laplacian 5 titik dengan kondisi batas bc."""
    xm, xp, ym, yp = koreksi_batas_2d(u, x, y, bc)
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (xm - 2 * u + xp) / dx**2 + (ym - 2 * u + yp) / dy**2

def lap9_bc(u, x, y, bc):
    """Laplacian 9 titik kompak dengan kondisi batas bc, dx = dy."""
    h = x[1] - x[0]
    sisi = sum(koreksi_batas_2d(u, x, y, bc))
    sudut = sum(diagonal_2d(u, x, y, bc))
    return (4 * sisi + sudut - 20 * u) / (6 * h**2)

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

def f(t, v, shape, x, y, bc, lap, D):
    """u_t = D lap u, vektor v = ravel(u) dengan urutan baris."""
    return D * lap(v.reshape(shape), x, y, bc).ravel()

D, t_akhir = 1.0, 0.05
kx, ky = np.pi / 2, 3 * np.pi / 2                  # mode sin sin
bc = (("D", 0.0), ("N", 0.0), ("D", 0.0), ("N", 0.0))
lima = [(1, 0), (-1, 0), (1, 1), (-1, 1)]
sembilan = lima + [((a, b), (0, 1)) for a in (1, -1) for b in (1, -1)]
lam = D * (kx**2 + ky**2)
print(f"lambda = {lam:.4f}, u(t_akhir) = exp(-lambda t) "
      f"= {np.exp(-lam * t_akhir):.4f}")
print("  N  stencil  nfev  njev  galat     ramalan   orde")
hasil = {}
for N in [16, 32, 64]:
    h = 1.0 / N
    x = y = np.arange(1, N + 1) * h              # x_1..x_N, y_1..y_N
    X, Y = np.meshgrid(x, y, indexing="ij")
    u0 = np.sin(kx * X) * np.sin(ky * Y)
    eksak = u0 * np.exp(-lam * t_akhir)
    for nama, lap, geser, periodik in [("5", lap5_bc, lima, False),
                                       ("9", lap9_bc, sembilan, True)]:
        pola = pola_roll(X.shape, geser, periodik)
        s = solve_ivp(f, (0, t_akhir), u0.ravel(), method="BDF",
                      rtol=1e-9, atol=1e-11, jac_sparsity=pola,
                      args=(X.shape, x, y, bc, lap, D))
        u = s.y[:, -1].reshape(X.shape)
        e = np.abs(u - eksak).max()
        a, b = kx * h, ky * h
        if nama == "5":
            lam_h = 4 * (np.sin(a / 2)**2 + np.sin(b / 2)**2) / h**2
        else:
            lam_h = (20 - 8 * np.cos(a) - 8 * np.cos(b)
                     - 4 * np.cos(a) * np.cos(b)) / (6 * h**2)
        ramal = t_akhir * abs(D * lam_h - lam) * np.exp(-lam * t_akhir)
        lama = hasil.get((nama, N // 2))
        orde = f"{np.log2(lama[0] / e):.2f}" if lama else "  - "
        hasil[(nama, N)] = (e, ramal, u - eksak, X, Y)
        print(f"{N:3d}  {nama} titik  {s.nfev:4d}  {s.njev:4d}  "
              f"{e:.3e}  {ramal:.3e}  {orde}")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.75),
                        width_ratios=[1, 1, 1.25])
e, r, d, X, Y = hasil[("5", 32)]
u = np.sin(kx * X) * np.sin(ky * Y)
pc = axs[0].pcolormesh(X, Y, u, cmap="RdBu_r", shading="nearest",
                       norm=TwoSlopeNorm(0, -1, 1), rasterized=True)
axs[0].contour(X, Y, u, [0.0], colors="k", linewidths=0.6)
axs[0].set_title("$u(x,y,0)$")
b = np.abs(d).max()
axs[1].pcolormesh(X, Y, d, cmap="RdBu_r", shading="nearest",
                  norm=TwoSlopeNorm(0, -b, b), rasterized=True)
axs[1].set_title(r"galat \texttt{lap5}, $N=32$")
for ax in axs[:2]:
    ax.set_aspect("equal")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("$x$", labelpad=-6)
    ax.set_ylabel("$y$", labelpad=-6)
for nama, warna in [("5", "C0"), ("9", "C1")]:
    NN = np.array([16, 32, 64])
    e = [hasil[(nama, n)][0] for n in NN]
    r = [hasil[(nama, n)][1] for n in NN]
    axs[2].loglog(1 / NN, e, warna + "o", ms=3,
                  label=rf"\texttt{{lap{nama}}}")
    axs[2].loglog(1 / NN, r, warna + "-", lw=0.7)
axs[2].set_xticks(1 / NN, ["1/16", "1/32", "1/64"])
axs[2].minorticks_off()
axs[2].set_xlabel("$h$")
axs[2].set_title("galat (titik) dan ramalan (garis)")
axs[2].legend(fontsize=6.5)
fig.savefig("../gambar/bab15_panas.pdf")
