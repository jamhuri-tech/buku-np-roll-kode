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

def green(X, Y, a, b, n_bayangan=4):
    """Potensial eksak muatan satuan di (a, b), kotak [0, 1]^2, u = 0."""
    g = np.zeros_like(X)
    for n in range(-n_bayangan, n_bayangan + 1):
        for tanda, yb in ((1, 2 * n + b), (-1, 2 * n - b)):
            c = np.cosh(np.pi * (Y - yb))
            g += tanda / (4 * np.pi) * np.log(
                (c - np.cos(np.pi * (X + a)))
                / (c - np.cos(np.pi * (X - a))))
    return g

def sebar(q, a, b, N):
    """Muatan q di (a, b) dibagi ke empat titik terdekat, dibagi h^2."""
    s = np.zeros((N + 1, N + 1))
    i, k = int(a * N), int(b * N)
    al, be = a * N - i, b * N - k
    s[i:i + 2, k:k + 2] = q * N**2 * np.outer([1 - al, al],
                                              [1 - be, be])
    return s[1:-1, 1:-1]

def pusatkan(q, a, b, N):
    """Muatan q diletakkan utuh di satu titik terdekat."""
    s = np.zeros((N - 1, N - 1))
    s[round(a * N) - 1, round(b * N) - 1] = q * N**2
    return s

bc = (("D", 0.0),) * 4
print("muatan di titik grid (1/4, 1/2):")
print("   N  galat r>0.1  orde  u di muatan   r_e / h     flux keluar")
lama = None
for N in (16, 32, 64, 128, 256):
    h, a, b = 1.0 / N, 0.25, 0.5
    x = y = np.arange(1, N) * h
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = selesaikan_cg(sebar(1.0, a, b, N), x, y, bc)
    jauh = np.hypot(X - a, Y - b) > 0.1
    e = np.abs(u[jauh] - green(X[jauh], Y[jauh], a, b)).max()
    eps = 1e-5
    reg = green(np.array(a + eps), np.array(b), a, b) \
        + np.log(eps) / (2 * np.pi)
    u0 = u[N // 4 - 1, N // 2 - 1]
    re = np.exp(2 * np.pi * (reg - u0))
    q = u[0].sum() + u[-1].sum() + u[:, 0].sum() + u[:, -1].sum()
    orde = "    " if lama is None else f"{np.log2(lama / e):4.2f}"
    print(f"{N:4d}   {e:.2e}   {orde}  {u0:11.6f}  {re / h:8.4f}"
          f"  {q:14.10f}")
    lama = e
print(f"teori r_e / h = {np.exp(-np.euler_gamma) / np.sqrt(8):.4f}")
print("muatan di luar titik grid (0.3, 0.55), galat r > 0.1:")
for nama, taruh in (("terdekat", pusatkan), ("disebar", sebar)):
    e = []
    for N in (16, 32, 64, 128, 256):
        a, b = 0.3, 0.55
        x = y = np.arange(1, N) / N
        X, Y = np.meshgrid(x, y, indexing="ij")
        u = selesaikan_cg(taruh(1.0, a, b, N), x, y, bc)
        jauh = np.hypot(X - a, Y - b) > 0.1
        beda = u[jauh] - green(X[jauh], Y[jauh], a, b)
        e.append(np.abs(beda).max())
    print(f"  {nama:8s} " + "  ".join(f"{v:.2e}" for v in e))

N = 64
x = y = np.arange(N + 1) / N
X, Y = np.meshgrid(x, y, indexing="ij")
s = sebar(1.0, 0.25, 0.5, N) + sebar(-1.0, 0.75, 0.5, N)
u = np.pad(selesaikan_cg(s, x[1:-1], y[1:-1], bc), 1)
ex, ey = np.gradient(-u, x, y)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.25))
axs[0].pcolormesh(X, Y, u, cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                  shading="gouraud", rasterized=True)
axs[0].streamplot(x, y, ex.T, ey.T, density=0.9, linewidth=0.6,
                  arrowsize=0.6, color="k")
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$", xlim=(0, 1),
           ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
xx = np.linspace(0, 1, 1002)
axs[1].plot(xx, green(xx, np.full_like(xx, 0.5), 0.25, 0.5), "k-",
            lw=0.8, label="eksak")
for N, g in ((16, "o"), (64, ".")):
    x = np.arange(1, N) / N
    u = selesaikan_cg(sebar(1.0, 0.25, 0.5, N), x, x, bc)
    axs[1].plot(x, u[:, N // 2 - 1], g, ms=3, label=f"$N={N}$")
axs[1].set(xlabel="$x$", ylabel="$u(x,1/2)$", ylim=(0, 1))
axs[1].legend()
fig.savefig("../gambar/bab19_muatan.pdf")
