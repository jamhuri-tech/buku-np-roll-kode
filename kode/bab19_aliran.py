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

def pintu(y, bawah, atas, laju):
    """Kecepatan di pintu; setengahnya tepat di tepi pintu."""
    d = np.minimum(y - bawah, atas - y)
    return laju * np.where(np.abs(d) < 1e-9, 0.5, 1.0 * (d > 0))

def bobot(n):
    """Bobot trapesium: 1 di tengah, 1/2 di kedua ujung."""
    w = np.ones(n)
    w[[0, -1]] = 0.5
    return w

def coba_cg(A, b, maks):
    """cg; kembalikan solusi, info, iterasi, dan residu relatif."""
    k = [0]
    def hitung(v):
        k[0] += 1
    with np.errstate(all="ignore"):
        v, info = cg(A, b, rtol=1e-11, maxiter=maks, callback=hitung)
    res = np.linalg.norm(b - A @ v) / np.linalg.norm(b)
    return v, info, k[0], res

def potensial(x, y, bc):
    """phi dari -lap phi = 0 dengan Neumann murni; rata-rata nol."""
    n = (x.size, y.size)
    W = np.outer(bobot(x.size), bobot(y.size)).ravel()
    A, b = sistem(np.zeros(n), x, y, bc)
    WA = LinearOperator(A.shape, dtype=float, matvec=lambda v:
                        W * (A @ v))
    Wb = W * b
    cacat = Wb.sum() * (x[1] - x[0]) * (y[1] - y[0])
    Wb = Wb - W * Wb.sum() / W.sum()
    v, info, k, res = coba_cg(WA, Wb, 20 * max(n))
    if info != 0:
        raise RuntimeError(f"cg tidak konvergen, info = {info}")
    return (v - W @ v / W.sum()).reshape(n), cacat

def eksak(X, Y):
    """phi (sampai konstanta) dan a = phi_x dari contoh mulus."""
    p = np.pi
    c1 = -(1 + np.cosh(2 * p)) / (p * np.sinh(2 * p))
    ch, sh = np.cosh(p * X), np.sinh(p * X)
    return (X + np.cos(p * Y) * (c1 * ch + sh / p),
            1 + np.cos(p * Y) * (c1 * p * sh + ch))

bc = (("N", lambda x, y: 1 + np.cos(np.pi * y)),
      ("N", lambda x, y: 1 - np.cos(np.pi * y)),
      ("N", 0.0), ("N", 0.0))
print("   N   galat phi   orde   galat a    orde    cacat")
lama = None
for N in (16, 32, 64, 128):
    x, y = np.arange(2 * N + 1) / N, np.arange(N + 1) / N
    X, Y = np.meshgrid(x, y, indexing="ij")
    p, cacat = potensial(x, y, bc)
    a = np.gradient(p, x, axis=0, edge_order=2)
    pe, ae = eksak(X, Y)
    W = np.outer(bobot(x.size), bobot(y.size))
    pe = pe - (W * pe).sum() / W.sum()
    e = np.array([np.abs(p - pe).max(), np.abs(a - ae).max()])
    o = ["    "] * 2 if lama is None else [f"{v:4.2f}"
                                           for v in np.log2(lama / e)]
    print(f"{N:4d}   {e[0]:.2e}   {o[0]}   {e[1]:.2e}   {o[1]}"
          f"   {cacat:8.1e}")
    lama = e

penuh = (("N", lambda x, y: 1.0 * (np.abs(y - 0.25) < 0.1501)),
         ("N", lambda x, y: 0.75 * (np.abs(y - 0.7) < 0.2001)),
         ("N", 0.0), ("N", 0.0))
N = 40
x, y = np.arange(2 * N + 1) / N, np.arange(N + 1) / N
A, b = sistem(np.zeros((x.size, y.size)), x, y, penuh)
W = np.outer(bobot(x.size), bobot(y.size)).ravel()
WA = LinearOperator(A.shape, dtype=float, matvec=lambda v: W * (A @ v))
rng = np.random.default_rng(1)
p, q = rng.standard_normal((2, b.size))
for nama, op in (("A", A), ("W A", WA)):
    print(f"simetri {nama:3s}: |p.Bq - q.Bp| / |p.Bq| = "
          f"{abs(p @ (op @ q) - q @ (op @ p)) / abs(p @ (op @ q)):.0e}")
Wb = W * b
Wp = Wb - W * Wb.sum() / W.sum()
print("dua pintu, tepi bernilai penuh, N = 40:")
for nama, op, rhs in (("A, b diproyeksi", A, Wp / W),
                      ("W A, W b", WA, Wb),
                      ("W A, W b diproyeksi", WA, Wp)):
    v, info, k, res = coba_cg(op, rhs, 2000)
    print(f"  {nama:20s} info {info:4d}  iterasi {k:4d}"
          f"  residu {res:.0e}")

print("tepi pintu bernilai setengah:")
print("   N   debit x=0.5  x=1.0    x=1.5   cacat   |a - psi_y|")
setengah = (("N", lambda x, y: pintu(y, 0.1, 0.4, 1.0)),
            ("N", lambda x, y: pintu(y, 0.5, 0.9, 0.75)),
            ("N", 0.0), ("N", 0.0))
psi0 = lambda x, y: np.clip(y - 0.1, 0, 0.3)
psi2 = lambda x, y: 0.75 * np.clip(y - 0.5, 0, 0.4)
bc_psi = (("D", psi0), ("D", psi2), ("D", 0.0), ("D", 0.3))
for N in (20, 40, 80, 160):
    h = 1.0 / N
    x, y = np.arange(2 * N + 1) * h, np.arange(N + 1) * h
    p, cacat = potensial(x, y, setengah)
    a = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / (2 * h)
    debit = [h * bobot(N + 1) @ a[int(c * N)] for c in (0.5, 1.0, 1.5)]
    A, b = sistem(np.zeros((2 * N - 1, N - 1)), x[1:-1], y[1:-1], bc_psi)
    v, info, k, res = coba_cg(A, b, 40 * N)
    psi = np.empty((x.size, y.size))
    psi[0], psi[-1] = psi0(0, y), psi2(2, y)
    psi[:, 0], psi[:, -1] = 0.0, 0.3
    psi[1:-1, 1:-1] = v.reshape(2 * N - 1, N - 1)
    apsi = (np.roll(psi, -1, 1) - np.roll(psi, 1, 1)) / (2 * h)
    tengah = slice(N // 2, 3 * N // 2 + 1)
    beda = np.abs(a - apsi)[tengah, 1:-1].max()
    print(f"{N:4d}   " + "  ".join(f"{d:.6f}" for d in debit)
          + f"  {cacat:8.1e}   {beda:.0e}")

X, Y = np.meshgrid(x, y, indexing="ij")
laju = np.hypot(*np.gradient(p, x, y))
fig, ax = plt.subplots(figsize=(4.843, 2.3))
pc = ax.pcolormesh(X, Y, laju, cmap="viridis", vmin=0, vmax=1,
                   shading="gouraud", rasterized=True)
ax.contour(X, Y, p, levels=np.arange(p.min(), p.max(), 0.03),
           colors="w", linewidths=0.4, linestyles="-")
ax.contour(X, Y, psi, levels=np.arange(0.03, 0.3, 0.03),
           colors="C3", linewidths=0.8)
ax.set(aspect="equal", xlabel="$x$", ylabel="$y$", xlim=(0, 2),
       ylim=(0, 1))
fig.colorbar(pc, ax=ax, shrink=0.8, label="laju", extend="max")
fig.savefig("../gambar/bab19_aliran.pdf")
