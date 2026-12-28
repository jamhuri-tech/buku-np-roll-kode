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

def f(t, w, shape, x, y, bc, Du, Dv, phi, mu):
    """Gray-Scott: w = [ravel(u), ravel(v)]."""
    u, v = w.reshape((2,) + shape)
    r = u * v**2
    fu = Du * lap5_bc(u, x, y, bc) - r + phi * (1 - u)
    fv = Dv * lap5_bc(v, x, y, bc) + r - (phi + mu) * v
    return np.concatenate([fu.ravel(), fv.ravel()])

def grid(N, L):
    """Grid periodik x_i = i h, i = 0..N-1."""
    h = L / N
    x = np.arange(N) * h
    return (x, x) + np.meshgrid(x, x, indexing="ij")

def benih(X, Y, L, rng=None):
    """u = 1, v = 0, kecuali bujur sangkar (atau Gauss) di tengah."""
    if rng is None:                               # benih mulus
        g = np.exp(-((X - L / 2)**2 + (Y - L / 2)**2) / 0.005)
        u, v = 1 - 0.5 * g, 0.5 * g
    else:
        kotak = (abs(X - L / 2) < 0.1) & (abs(Y - L / 2) < 0.1)
        u, v = np.where(kotak, 0.5, 1.0), np.where(kotak, 0.25, 0.0)
        u = u + 0.01 * rng.standard_normal(X.shape)
        v = v + 0.01 * rng.standard_normal(X.shape)
    return np.concatenate([u.ravel(), v.ravel()])

def seragam(phi, mu):
    """Keadaan seragam tak trivial (u, v), bila ada."""
    c = phi + mu
    akar = 1 - 4 * c**2 / phi
    if akar < 0:
        return []
    vv = phi * (1 + np.array([1, -1]) * np.sqrt(akar)) / (2 * c)
    return [(1 - c * v / phi, v) for v in vv]

L, Du, Dv = 2.5, 2e-5, 1e-5
bc = (("P", None),) * 4
kasus = [(0.035, 0.065, "bintik membelah"), (0.04, 0.06, "labirin"),
         (0.03, 0.055, "lubang"), (0.06, 0.062, "cacing")]
for phi, mu, nama in kasus:
    teks = ", ".join(f"({u:.4f}, {v:.4f})" for u, v in seragam(phi, mu))
    print(f"phi = {phi}, mu = {mu}: seragam lain {teks or 'tidak ada'}")

phi, mu, nama = kasus[1]
print(f"uji grid ({nama}), L = 0.5, benih Gauss, t = 100:")
hasil = []
for N in [32, 64, 128, 256]:
    x, y, X, Y = grid(N, 0.5)
    s = solve_ivp(f, (0, 100), benih(X, Y, 0.5), method="RK45",
                  rtol=1e-9, atol=1e-11,
                  args=(X.shape, x, y, bc, Du, Dv, phi, mu))
    hasil.append(s.y[N * N:, -1].reshape(N, N))
    if N > 32:
        e = np.abs(hasil[-1][::2, ::2] - hasil[-2]).max()
        print(f"  N = {N:3d}: nfev {s.nfev:5d}, maks |v_N - v_N/2| = "
              f"{e:.3e}")

phi, mu, nama = kasus[0]
x, y, X, Y = grid(128, L)
w0 = benih(X, Y, L, np.random.default_rng(0))
for metode in ["RK45", "BDF"]:
    kw = {}
    if metode == "BDF":
        geseran = [(1, 1), (-1, 1), (1, 2), (-1, 2), (1, 0)]
        kw["jac_sparsity"] = pola_roll((2, 128, 128), geseran)
    s = solve_ivp(f, (0, 500), w0, method=metode, rtol=1e-4,
                  atol=1e-7, args=(X.shape, x, y, bc, Du, Dv, phi, mu),
                  **kw)
    print(f"N = 128, t = 500, {metode}: langkah {s.t.size - 1}, "
          f"nfev {s.nfev}, njev {s.njev}, nlu {s.nlu}")

x, y, X, Y = grid(192, L)
t_simpan = [500, 1000, 2000, 6000]
akhir = []
for phi, mu, nama in kasus:
    s = solve_ivp(f, (0, t_simpan[-1]), benih(X, Y, L,
                  np.random.default_rng(0)), method="RK45", rtol=1e-4,
                  atol=1e-7, t_eval=t_simpan,
                  args=(X.shape, x, y, bc, Du, Dv, phi, mu))
    V = s.y[X.size:].T.reshape(-1, 192, 192)
    akhir.append(V[-1])
    if nama == "bintik membelah":
        bingkai = V
    print(f"{nama:16s}: nfev {s.nfev}, v di [{V[-1].min():.3f}, "
          f"{V[-1].max():.3f}], median {np.median(V[-1]):.3f}")

fig, axs = plt.subplots(2, 4, figsize=(4.843, 2.75))
for ax, V, (phi, mu, nama) in zip(axs[0], akhir, kasus):
    ax.imshow(V.T, origin="lower", extent=(0, L, 0, L), cmap="magma",
              vmin=0, vmax=0.45, interpolation="bilinear")
    ax.set_title(f"{nama}\n$\\phi={phi}$, $\\mu={mu}$", fontsize=7)
for ax, V, tj in zip(axs[1], bingkai, t_simpan):
    im = ax.imshow(V.T, origin="lower", extent=(0, L, 0, L),
                   cmap="magma", vmin=0, vmax=0.45,
                   interpolation="bilinear")
    ax.set_title(f"$t={tj}$", fontsize=7)
for ax in axs.flat:
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02).set_label("$v$",
                                                         rotation=0)
fig.savefig("../gambar/bab16_gray_scott.pdf")
