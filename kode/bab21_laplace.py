import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import jn_zeros
import matplotlib.pyplot as plt

def hantu(u, sisi, dr):
    """Ghost point grid sel di luar tepi lingkaran.

    sisi: ("D", g) nilai u; ("N", p) turunan ke arah luar domain;
    ("R", (beta, u_inf)) dengan -u_n = beta (u - u_inf). Data berupa
    bilangan atau array sepanjang theta.
    """
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + dr * data
    b, u_inf = data[0] * dr, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def lap_polar(u, r, dr, bc):
    """Laplacian polar 5 titik; bc = (dalam, luar), dalam None: pusat."""
    um = np.roll(u, 1, axis=0)
    up = np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r, dt = r[:, None], 2 * np.pi / u.shape[1]
    radial = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r
    sudut = np.roll(u, 1, axis=1) - 2 * u + np.roll(u, -1, axis=1)
    return radial / dr**2 + sudut / (r * dt)**2

def grid_polar(N, Nt, a=0.0, b=1.0):
    """r_i = a + (i + 1/2) dr di a < r < b dan theta_k = k dt."""
    dr = (b - a) / N
    r = a + (np.arange(N) + 0.5) * dr
    return r, dr, np.arange(Nt) * 2 * np.pi / Nt

def matriks_polar(r, dr, Nt, bc):
    """Matriks sparse lap_polar dengan data batas nol."""
    nol = [None if s is None else
           (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0) for s in bc]
    kiri, kanan = (r - dr / 2) / r, (r + dr / 2) / r
    d = np.outer(-kiri - kanan, np.ones(Nt))
    d[-1] += kanan[-1] * hantu(1.0, nol[1], dr)
    if nol[0] is not None:
        d[0] += kiri[0] * hantu(1.0, nol[0], dr)
    R = sparse.diags([kiri[1:], kanan[:-1]], [-1, 1]) / dr**2
    I = np.eye(Nt)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    T = sparse.csr_matrix(T) / (2 * np.pi / Nt)**2
    return (sparse.kron(R, sparse.eye(Nt))
            + sparse.diags(d.ravel() / dr**2)
            + sparse.kron(sparse.diags(1 / r**2), T)).tocsc()

# 1) Entri pusat dikalikan nol; matriks dan bobot luas
N, Nt = 16, 32
r, dr, th = grid_polar(N, Nt)
nol = (None, ("D", 0.0))
u = np.random.default_rng(1).standard_normal((N, Nt))
print("faktor sisi pusat (r_0 - dr/2) =", r[0] - dr / 2)
rr = r[:, None]
hasil = []
for pusat in (np.roll(u, 1, axis=0)[0], np.roll(u[0], Nt // 2),
              np.full(Nt, 1e6)):
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    um[0], up[-1] = pusat, -u[-1]
    hasil.append((um - 2 * u + up) / dr**2 + (up - um) / (2 * dr * rr))
print("u_rr + u_r/r dengan tiga isi um[0]: selisih "
      f"{np.abs(hasil[1] - hasil[0]).max():.0e} dan "
      f"{np.abs(hasil[2] - hasil[0]).max():.0e}")
A = matriks_polar(r, dr, Nt, nol)
W = sparse.kron(sparse.diags(r), sparse.eye(Nt))
beda = A @ u.ravel() - lap_polar(u, r, dr, nol).ravel()
print(f"matriks vs np.roll: {np.abs(beda).max() * dr**2:.0e}")
print(f"simetri: |A - A^T| = {abs(A - A.T).max():.0f}, "
      f"|WA - (WA)^T| = {abs(W @ A - (W @ A).T).max():.0e}")

# 2) Nilai eigen mode sudut m = 0, 1, 2
print("-lap u = lambda u: galat relatif lambda (orde)")
print("   N   Nt     m = 0             m = 1             m = 2")
lama = None
for N in (10, 20, 40, 80):
    r, dr, th = grid_polar(N, 2 * N)
    A = matriks_polar(r, dr, 2 * N, nol)
    w = np.repeat(np.sqrt(r), 2 * N)
    B = sparse.diags(w) @ A @ sparse.diags(1 / w)     # simetris
    lam = np.sort(eigsh(-(B + B.T) / 2, 6, sigma=0,
                        v0=np.ones(w.size) + w)[0])[[0, 1, 3]]
    acu = np.array([jn_zeros(m, 1)[0]**2 for m in (0, 1, 2)])
    e = np.abs(lam / acu - 1)
    o = ["  - "] * 3 if lama is None else [
        f"{v:.2f}" for v in np.log2(lama / e)]
    print(f"{N:4d} {2 * N:4d}   " + "   ".join(
        f"{a:.2e} ({b})" for a, b in zip(e, o)))
    lama = e

# 3) Piringan: polar dibandingkan dengan mask pada grid persegi
def tetangga(w):
    """[kiri, kanan, bawah, atas] dengan np.roll."""
    return [np.roll(w, s, axis=a) for a in (0, 1) for s in (1, -1)]

def matriks_mask(m):
    """Matriks tetangga antar-titik aktif dan nomor titik aktif."""
    n = np.count_nonzero(m)
    nomor = np.full(m.shape, -1)
    nomor[m] = np.arange(n)
    T = sparse.csr_matrix((n, n))
    for t in tetangga(nomor):
        ok = m & (t >= 0)
        T = T + sparse.csr_matrix((np.ones(np.count_nonzero(ok)),
                                   (nomor[ok], t[ok])), shape=(n, n))
    return T, nomor

def potong(jarak, m):
    """theta: jarak ke batas dibagi h, ke keempat arah; 1 di dalam."""
    th = []
    for jt, mt in zip(tetangga(jarak), tetangga(m)):
        beda = np.where(m & ~mt, jarak - jt, -1.0)
        th.append(np.where(m & ~mt, jarak / beda, 1.0))
    return th

def titik_potong(X, Y, th, h):
    """Koordinat titik potong di keempat arah."""
    return [(X - th[0] * h, Y), (X + th[1] * h, Y),
            (X, Y - th[2] * h), (X, Y + th[3] * h)]

def lap_potong(u, m, th, gb, h):
    """Laplacian 5 titik; tetangga pasif diganti u + (g - u)/theta."""
    d = 0.0
    for ut, mt, t, g in zip(tetangga(u), tetangga(m), th, gb):
        d = d + np.where(mt, ut - u, (g - u) / t)
    return np.where(m, d / h**2, 0.0)

def sistem_potong(m, th, gb, h):
    """Matriks -lap_potong di titik aktif dan suku data batasnya."""
    T, nomor = matriks_mask(m)
    d = sum(np.where(mt, 1.0, 1 / t) for mt, t in zip(tetangga(m), th))
    b = lap_potong(np.zeros(m.shape), m, th, gb, h)[m]
    return ((sparse.diags(d[m]) - T) / h**2).tocsc(), b

def harmonik(X, Y):
    return np.exp(X) * np.sin(Y)

def galat_mask(N, mode, geser):
    """Banyaknya titik aktif dan galat maksimum, seperti Bab 20."""
    h = 2.5 / N
    x = -1.25 + (np.arange(N) + geser) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    jarak = np.hypot(X, Y) - 1
    m = jarak < -1e-10
    t = [np.ones(m.shape)] * 4 if mode == "tangga" else potong(jarak, m)
    gb = [harmonik(*c) for c in titik_potong(X, Y, t, h)]
    A, b = sistem_potong(m, t, gb, h)
    u = spsolve(A, 1 + b)
    ref = (1 - X**2 - Y**2) / 4 + harmonik(X, Y)
    return m.sum(), np.abs(u - ref[m]).max()

def galat_polar(N, Nt):
    """Banyaknya titik, galat u, galat u_r di tepi (2 rumus), dan u."""
    r, dr, th = grid_polar(N, Nt)
    X, Y = r[:, None] * np.cos(th), r[:, None] * np.sin(th)
    c, s = np.cos(th), np.sin(th)
    g = harmonik(c, s)
    bc = (None, ("D", g))
    b = 1 + lap_polar(np.zeros(X.shape), r, dr, bc)
    u = spsolve(-matriks_polar(r, dr, Nt, bc), b.ravel()).reshape(X.shape)
    ref = (1 - X**2 - Y**2) / 4 + harmonik(X, Y)
    tepi = np.exp(c) * (c * np.sin(s) + s * np.cos(s)) - 0.5
    flux = (g - u[-1]) / (dr / 2)
    tiga = (8 * g - 9 * u[-1] + u[-2]) / (3 * dr)
    return (u.size, np.abs(u - ref).max(), np.abs(flux - tepi).max(),
            np.abs(tiga - tepi).max(), u)

print("-lap u = 1 + data batas: banyaknya titik dan galat maksimum")
print("     tangga              terpotong           polar")
letak = np.random.default_rng(3).random(12)
data = []
for N, Np in ((20, 10), (40, 20), (80, 40), (160, 80)):
    baris = []
    for mode in ("tangga", "terpotong"):
        c = np.array([galat_mask(N, mode, s) for s in letak]).mean(0)
        baris += [c[0], c[1]]
    baris += galat_polar(Np, 2 * Np)[:2]
    data.append(baris)
    print("".join(f"  {n:6.0f}  {e:.2e}  "
                  for n, e in zip(baris[::2], baris[1::2])))
data = np.array(data, dtype=float)

print("polar, sekitar 3200 titik: pengaruh Nt / N")
for N, Nt in ((56, 56), (40, 80), (33, 98), (28, 114), (20, 160)):
    print(f"  {N:3d} x {Nt:3d}: {galat_polar(N, Nt)[1]:.2e}")
print("polar: galat maksimum u_r di tepi")
print("   N   flux skema   orde   tiga titik   orde")
lama = None
for N in (20, 40, 80, 160):
    e = np.array(galat_polar(N, 2 * N)[2:4])
    o = ["  - "] * 2 if lama is None else [
        f"{v:.2f}" for v in np.log2(lama / e)]
    lama = e
    print(f"{N:4d}   {e[0]:.2e}     {o[0]}   {e[1]:.2e}     {o[1]}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.35),
                        width_ratios=[1, 1.15])
Np, Ntp = 10, 20
r, dr, th = grid_polar(Np, Ntp)
u = galat_polar(Np, Ntp)[-1]
tepi_t = np.append(th, 2 * np.pi) - np.pi / Ntp
tepi_r = np.arange(Np + 1) * dr
TT, RR = np.meshgrid(tepi_t, tepi_r)
pc = axs[0].pcolormesh(RR * np.cos(TT), RR * np.sin(TT), u,
                       edgecolors="w", lw=0.2, rasterized=True)
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
           xticks=[-1, 0, 1], yticks=[-1, 0, 1])
fig.colorbar(pc, ax=axs[0], shrink=0.75, label="$u$")
for j, (nama, w) in enumerate((("tangga", "C0"), ("terpotong", "C3"),
                               ("polar", "k"))):
    axs[1].loglog(data[:, 2 * j], data[:, 2 * j + 1], "o-", ms=3,
                  color=w, label=nama)
axs[1].set(xlabel="banyaknya titik", ylabel="galat maksimum")
axs[1].legend(loc="lower left")
fig.savefig("../gambar/bab21_laplace.pdf")
