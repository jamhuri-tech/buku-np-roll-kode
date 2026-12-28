import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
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

def bc_nol(bc):
    """Kondisi batas yang sama dengan data nol."""
    return tuple((j, (d[0], 0.0) if j == "R" else 0.0) for j, d in bc)

def sistem(s, x, y, bc):
    """A (LinearOperator) dan b dari -lap u = s dengan batas bc."""
    n, bc0 = s.shape, bc_nol(bc)
    A = LinearOperator((s.size, s.size), dtype=float, matvec=lambda v:
                       -lap5_bc(v.reshape(n), x, y, bc0).ravel())
    return A, (s + lap5_bc(np.zeros(n), x, y, bc)).ravel()

def selesaikan_cg(s, x, y, bc, rtol=1e-11):
    """Selesaikan -lap u = s dengan cg; galat jika tidak konvergen."""
    A, b = sistem(s, x, y, bc)
    v, info = cg(A, b, rtol=rtol, maxiter=20 * max(s.shape))
    if info != 0:
        raise RuntimeError(f"cg tidak konvergen, info = {info}")
    return v.reshape(s.shape)

def eksak(X, Y, n_suku=400):
    """Deret Laplace: u = 1 di sisi atas, 0 di tiga sisi lain."""
    u = np.zeros_like(X)
    for m in range(1, 2 * n_suku, 2):
        a = m * np.pi
        rasio = np.exp(a * (Y - 1)) * (1 - np.exp(-2 * a * Y)) \
            / (1 - np.exp(-2 * a))              # sinh(aY) / sinh(a)
        u += 4 / a * np.sin(a * X) * rasio
    return u

def muatan_sisi(u, x, y, bc):
    """Integral u_n (turunan ke luar) di sisi kiri, kanan, bawah, atas."""
    h = x[1] - x[0]
    xm, xp, ym, yp = koreksi_batas_2d(u, x, y, bc)
    return ((xm - u)[0].sum(), (xp - u)[-1].sum(),
            (ym - u)[:, 0].sum(), (yp - u)[:, -1].sum())

bc = (("D", 0.0), ("D", 0.0), ("D", 0.0), ("D", 1.0))
print("   N  u(1/2,1/2)-1/4  galat total  galat y<=3/4  orde"
      "  muatan atas  jumlah")
lama = None
for N in (16, 32, 64, 128, 256):
    h = 1.0 / N
    x = y = np.arange(1, N) * h
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = selesaikan_cg(np.zeros_like(X), x, y, bc)
    e = np.abs(u - eksak(X, Y))
    luar = e[Y <= 0.75].max()
    q = muatan_sisi(u, x, y, bc)
    orde = "    " if lama is None else f"{np.log2(lama / luar):4.2f}"
    print(f"{N:4d}   {u[N // 2 - 1, N // 2 - 1] - 0.25:13.1e}"
          f"  {e.max():11.2e}  {luar:12.2e}  {orde}"
          f"  {q[3]:11.4f}  {sum(q):6.0e}")
    lama = luar
print(f"tambahan muatan per penggandaan N: teori {4/np.pi*np.log(2):.4f}")

rng = np.random.default_rng(1)
N = 32
x = y = np.arange(1, N) / N
acak = [rng.uniform(-1, 1, N - 1) for _ in range(4)]
bc_acak = tuple(("D", lambda xb, yb, g=g: g) for g in acak)
u = selesaikan_cg(np.zeros((N - 1, N - 1)), x, y, bc_acak)
print(f"data batas acak: batas [{np.min(acak):.4f}, {np.max(acak):.4f}]"
      f", dalam [{u.min():.4f}, {u.max():.4f}]")

N = 64
x = y = np.arange(N + 1) / N
X, Y = np.meshgrid(x, y, indexing="ij")
u = np.zeros((N + 1, N + 1))
u[:, -1] = 1.0
u[[0, -1], -1] = 0.5
xd = x[1:-1]
u[1:-1, 1:-1] = selesaikan_cg(np.zeros((N - 1, N - 1)), xd, xd, bc)
ex, ey = np.gradient(-u, x, y)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.25))
pc = axs[0].pcolormesh(X, Y, u, shading="gouraud", cmap="viridis",
                       rasterized=True)
axs[0].contour(X, Y, u, levels=np.arange(0.1, 1, 0.1), colors="w",
               linewidths=0.6)
fig.colorbar(pc, ax=axs[0], shrink=0.85, label="$u$")
axs[0].set_title("potensial")
axs[1].contour(X, Y, u, levels=np.arange(0.1, 1, 0.1), colors="0.7",
               linewidths=0.6)
axs[1].streamplot(x, y, ex.T, ey.T, density=0.8, linewidth=0.7,
                  arrowsize=0.6, color="C3")
axs[1].set_title("medan listrik")
for ax in axs:
    ax.set(aspect="equal", xlabel="$x$", ylabel="$y$", xlim=(0, 1),
           ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
fig.savefig("../gambar/bab19_kotak.pdf")
