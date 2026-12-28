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

def residu(u, b, x, bc0=(("D", 0.0),) * 4):
    """r = b - A u dengan data batas nol."""
    return b + lap5_bc(u, x, x, bc0)

def haluskan(u, b, x, urutan, bc0=(("D", 0.0),) * 4):
    """Setengah sapuan Gauss-Seidel per warna: 0 merah, 1 hitam."""
    h = x[1] - x[0]
    warna = np.indices(u.shape).sum(axis=0) % 2
    for c in urutan:
        gs = (sum(koreksi_batas_2d(u, x, x, bc0)) + h**2 * b) / 4
        u = np.where(warna == c, gs, u)
    return u

def kasarkan(r):
    """Restriksi full weighting ke setiap titik kedua."""
    for axis in (0, 1):
        r = (np.roll(r, 1, axis) + 2 * r + np.roll(r, -1, axis)) / 4
    return r[1::2, 1::2]

def interpolasi(ek):
    """Interpolasi bilinear dari grid kasar ke grid halus."""
    n = 2 * ek.shape[0] + 1
    e = np.zeros((n, n))
    e[1::2, 1::2] = ek
    for axis in (0, 1):
        e = e + (np.roll(e, 1, axis) + np.roll(e, -1, axis)) / 2
    return e

def siklus_v(u, b, N, akhir=(0, 1)):
    """Satu siklus V untuk A u = b pada N selang (N pangkat dua)."""
    if N == 2:
        return b / 16                    # satu titik: (4 / h^2) u = b
    x = np.arange(1, N) / N
    u = haluskan(u, b, x, (0, 1))
    rk = kasarkan(residu(u, b, x))
    ek = siklus_v(np.zeros_like(rk), rk, N // 2, akhir)
    return haluskan(u + interpolasi(ek), b, x, akhir)

def prakondisi(N):
    """Satu siklus V simetris dari tebakan nol, untuk cg."""
    n = N - 1
    return LinearOperator((n * n, n * n), dtype=float, matvec=lambda r:
                          siklus_v(np.zeros((n, n)), r.reshape(n, n),
                                   N, akhir=(1, 0)).ravel())

def multigrid(b, N, akhir=(0, 1), tol=1e-10, maks=50):
    """Ulangi siklus V; kembalikan solusi dan riwayat residu."""
    x = np.arange(1, N) / N
    u, rw, nb = np.zeros_like(b), [1.0], np.linalg.norm(b)
    while rw[-1] > tol and len(rw) <= maks:
        u = siklus_v(u, b, N, akhir)
        rw.append(np.linalg.norm(residu(u, b, x)) / nb)
    return u, np.array(rw)

um = lambda x, y: np.exp(x * y)                   # solusi manufaktur
bc = (("D", um),) * 4
hasil, lama = {}, None
print("   N  V (0,1)  faktor  V (1,0)  faktor     cg  cg + V"
      "   galat     orde")
for N in (16, 32, 64, 128, 256, 512):
    x = np.arange(1, N) / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    A, b = sistem(-(X**2 + Y**2) * um(X, Y), x, x, bc)
    teks = f"{N:4d}"
    for akhir in ((1, 0), (0, 1)):
        u, rw = multigrid(b.reshape(N - 1, N - 1), N, akhir)
        faktor = (rw[-1] / rw[2])**(1 / (len(rw) - 3))
        kolom = f"  {len(rw) - 1:7d}  {faktor:.4f}"
        teks = f"{N:4d}" + kolom + teks[4:]
    n_iter = []
    for M in (None, prakondisi(N)):
        r = []
        v, info = cg(A, b, rtol=1e-10, M=M, callback=lambda v: r.append(
            np.linalg.norm(b - A @ v) / np.linalg.norm(b)))
        n_iter.append(len(r) if info == 0 else -1)
        hasil[N, M is None] = np.array(r)
    hasil[N] = rw
    e = np.abs(u - um(X, Y)).max()
    orde = "    " if lama is None else f"{np.log2(lama / e):4.2f}"
    print(teks + f"  {n_iter[0]:5d}  {n_iter[1]:6d}   {e:.2e}  {orde}")
    lama = e

N = 32
x = np.arange(1, N) / N
rng = np.random.default_rng(1)
p, q = rng.standard_normal((2, (N - 1)**2))
M, A = prakondisi(N), sistem(np.zeros((N - 1, N - 1)), x, x, bc)[0]
print(f"simetri siklus V simetris: |p.Mq - q.Mp| / |p.Mq| = "
      f"{abs(p @ (M @ q) - q @ (M @ p)) / abs(p @ (M @ q)):.0e}")
kasar = rng.standard_normal((N // 2 - 1, N // 2 - 1))
halus = rng.standard_normal((N - 1, N - 1))
kiri = (interpolasi(kasar) * halus).sum()
print(f"adjoin: |<Pe, r> - 4 <e, Rr>| = "
      f"{abs(kiri - 4 * (kasar * kasarkan(halus)).sum()):.0e}")

e = rng.uniform(-1, 1, (N - 1, N - 1))
nol = np.zeros_like(e)
fig = plt.figure(figsize=(4.843, 3.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])
for j, judul in enumerate(("awal", "1 sapuan", "5 sapuan")):
    for _ in range((0, 1, 4)[j]):
        e = haluskan(e, nol, x, (0, 1))
    ax = fig.add_subplot(gs[0, j])
    b_maks = np.abs(e).max()
    ax.pcolormesh(x, x, e.T, cmap="RdBu_r", vmin=-b_maks, vmax=b_maks,
                  rasterized=True)
    ax.set(aspect="equal", xticks=[], yticks=[],
           title=f"{judul}, maks {b_maks:.2f}")
ax = fig.add_subplot(gs[1, :])
for N, w in ((32, "C0"), (128, "C1"), (512, "C2")):
    ax.semilogy(hasil[N, True], "--", c=w, lw=0.8)
    ax.semilogy(hasil[N], "o-", c=w, ms=2.5, label=f"$N={N}$")
ax.set(xlabel="iterasi atau siklus", ylabel="residu relatif",
       xlim=(0, 100), ylim=(1e-11, 10))
ax.legend(loc="lower left", bbox_to_anchor=(0.2, 0.02))
fig.savefig("../gambar/bab19_multigrid.pdf")
