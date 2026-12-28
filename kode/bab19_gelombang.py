import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import hankel1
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

def matriks_9warna(op, nx, ny):
    """Matriks sparse operator linear 9 titik dari 9 penerapan op."""
    i, k = np.indices((nx, ny))
    warna = (i + 3 * k) % 9
    baris, kolom, nilai = [], [], []
    for c in range(9):
        a = op((warna == c).astype(float))
        d = (c - warna + 4) % 9 - 4          # d = di + 3 dk
        di = (d + 1) % 3 - 1
        dk = (d - di) // 3
        ok = (a != 0) & (i + di >= 0) & (i + di < nx) \
            & (k + dk >= 0) & (k + dk < ny)
        baris.append((i * ny + k)[ok])
        kolom.append(((i + di) * ny + k + dk)[ok])
        nilai.append(a[ok])
    return sparse.csr_matrix((np.concatenate(nilai),
                              (np.concatenate(baris),
                               np.concatenate(kolom))),
                             shape=(nx * ny, nx * ny))

def helmholtz(kap2, x, y, bc):
    """Selesaikan lap u + kap2 u = 0; kap2: bilangan atau array."""
    nx, ny = x.size, y.size
    bc0 = bc_nol(bc)
    A = matriks_9warna(lambda v: lap5_bc(v.astype(complex), x, y, bc0),
                       nx, ny)
    A = A + sparse.diags(np.broadcast_to(kap2, (nx, ny)).ravel())
    b = -lap5_bc(np.zeros((nx, ny), dtype=complex), x, y, bc)
    lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A",
              diag_pivot_thresh=0.01, options=dict(SymmetricMode=True))
    return lu.solve(b.ravel()).reshape(nx, ny)

def datar(kap, c, s, x, y):
    """Data Robin supaya solusinya exp(i kap (c x + s y))."""
    w = lambda xb, yb: np.exp(1j * kap * (c * xb + s * yb))
    beta = -1j * kap                     # u_n = i kap u: keluar bebas
    return (("R", (beta, (1 + c) * w(x[0], y))),
            ("R", (beta, (1 - c) * w(x[-1], y))),
            ("R", (beta, (1 + s) * w(x, y[0]))),
            ("R", (beta, (1 - s) * w(x, y[-1]))))

def uji_datar(n, N, kap2h, sudut):
    """Galat maksimum gelombang datar, n panjang gelombang per sisi."""
    kap = 2 * np.pi * n
    c, s = np.cos(sudut), np.sin(sudut)
    x = np.arange(N + 1) / N
    u = helmholtz(kap2h(kap, 1 / N), x, x, datar(kap, c, s, x, x))
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.abs(u - np.exp(1j * kap * (c * X + s * Y))).max()

biasa = lambda kap, h: kap**2
sesuai = lambda kap, h: kap**2 * (1 - (kap * h)**2 / 16)
th = np.radians(20)
c4 = np.cos(th)**4 + np.sin(th)**4
jarak = np.cos(th) + np.sin(th)          # lintasan terjauh di kotak
print("gelombang datar 20 derajat; g = 2 pi / (kap h)")
print("  n    N   g     galat     galat (kap disesuaikan)"
      "  ramalan fase")
for n, N in ((2, 20), (4, 40), (8, 80), (16, 160)):
    fase = (2 * np.pi * n)**3 / N**2 * c4 / 24 * jarak
    e1, e2 = [uji_datar(n, N, k, th) for k in (biasa, sesuai)]
    print(f"{n:3d}  {N:3d}  {N / n:4.1f}  {e1:.2e}  {e2:.2e}"
          f"  {fase:21.2e}")
print("kap^3 h^2 tetap:")
for n in (2, 4, 6, 8):
    N = round(20 * (n / 2)**1.5)
    fase = (2 * np.pi * n)**3 / N**2 * c4 / 24 * jarak
    e1, e2 = [uji_datar(n, N, k, th) for k in (biasa, sesuai)]
    print(f"{n:3d}  {N:3d}  {N / n:4.1f}  {e1:.2e}  {e2:.2e}"
          f"  {fase:21.2e}")

def celah(x):
    """Data layar: 1 di dua celah selebar 1, 1/2 di tepi celah."""
    d = np.abs(np.abs(x) - 2) - 0.5
    return np.where(np.abs(d) < 1e-9, 0.5, 1.0 * (d < 0))

def huygens(X, Y, kap, n=200):
    """Integral Rayleigh-Sommerfeld 2D dari kedua celah."""
    t = (np.arange(n) + 0.5) / n
    u = np.zeros(X.shape, dtype=complex)
    for xs in np.concatenate([-2.5 + t, 1.5 + t]):
        r = np.hypot(X - xs, Y)
        u += 0.5j * kap * Y / r * hankel1(1, kap * r) / n
    return u

kap, lx, ly, lapis = 2 * np.pi, 8.0, 12.0, 2.0
print("celah ganda: galat relatif L2 di |x| < 6, 1 < y < 10")
hasil = {}
for h in (1 / 8, 1 / 16):
    x = np.arange(-round(lx / h), round(lx / h) + 1) * h
    y = np.arange(1, round(ly / h) + 1) * h
    X, Y = np.meshgrid(x, y, indexing="ij")
    beta = -1j * kap
    bc = (("R", (beta, 0.0)), ("R", (beta, 0.0)),
          ("D", lambda xb, yb: celah(xb)), ("R", (beta, 0.0)))
    dalam = (np.abs(X) < 6) & (Y > 1) & (Y < 10)
    ref = huygens(X[dalam], Y[dalam], kap)
    d = np.maximum(np.abs(X) - (lx - lapis), Y - (ly - lapis))
    serap = 0.5 * (np.clip(d, 0, None) / lapis)**2
    for nama, k2 in (("Robin", kap**2),
                     ("Robin, sesuai", sesuai(kap, h)),
                     ("Robin + lapisan", kap**2 * (1 + 1j * serap)),
                     ("sesuai + lapisan",
                      sesuai(kap, h) * (1 + 1j * serap))):
        u = helmholtz(k2, x, y, bc)
        e = np.linalg.norm(u[dalam] - ref) / np.linalg.norm(ref)
        print(f"  h = 1/{round(1 / h):2d}  {nama:17s}  {e:.4f}")
        hasil[nama] = u

y0 = 9.0
k0 = round(y0 / h) - 1
xx = np.linspace(-6, 6, 601)
acu = np.abs(huygens(xx, np.full_like(xx, y0), kap))**2
ip = np.abs(hasil["sesuai + lapisan"][:, k0])**2
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.4),
                        width_ratios=[1.15, 1])
u = hasil["sesuai + lapisan"]
axs[0].pcolormesh(X, Y, u.real, cmap="RdBu_r", vmin=-0.6, vmax=0.6,
                  shading="gouraud", rasterized=True)
axs[0].plot([-6, 6, 6, -6, -6], [0, 0, 10, 10, 0], "k--", lw=0.5)
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$")
axs[1].plot(xx, acu, "k-", lw=0.8, label="integral")
axs[1].plot(x[::4], ip[::4], "o", ms=2.2, c="C3", label="grid")
axs[1].set(xlabel="$x$", ylabel="$|u(x,9)|^2$", xlim=(-6, 6),
           xticks=[-5, 0, 5], ylim=(0, 0.55))
axs[1].legend(loc="upper right", fontsize=7)
fig.savefig("../gambar/bab19_gelombang.pdf")
