import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import jn_zeros
import matplotlib.pyplot as plt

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

def lingkaran(N, geser):
    """Grid di [-1.25, 1.25]^2; pusat lingkaran digeser terhadapnya."""
    h = 2.5 / N
    x = -1.25 + (np.arange(N) + geser) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    jarak = np.hypot(X, Y) - 1               # negatif di dalam
    m = jarak < -1e-10
    return X, Y, h, jarak, m

def uji(N, geser):
    """Galat (selaput, manufaktur, lambda_1) untuk tangga dan potong."""
    X, Y, h, jarak, m = lingkaran(N, geser)
    lam = jn_zeros(0, 1)[0]**2
    v0 = np.ones(np.count_nonzero(m))
    g = lambda X, Y: np.exp(X) * np.sin(Y)
    th, satu = potong(jarak, m), [np.ones(m.shape)] * 4
    hasil = []
    for t in (satu, th):
        tp = titik_potong(X, Y, t, h)
        nol = [0.0 * X] * 4
        A, _ = sistem_potong(m, t, nol, h)
        b = sistem_potong(m, t, [g(*c) for c in tp], h)[1]
        u, w = spsolve(A, v0), spsolve(A, v0 + b)
        u0 = (1 - X**2 - Y**2) / 4
        hasil.append([np.abs(u - u0[m]).max(),
                      np.abs(w - (u0 + g(X, Y))[m]).max(),
                      eigsh(A, 1, sigma=0, v0=v0)[0][0] / lam - 1])
    return hasil

rng = np.random.default_rng(3)
X, Y, h, jarak, m = lingkaran(40, 0.3)
th = potong(jarak, m)
A, _ = sistem_potong(m, th, [0.0 * X] * 4, h)
v = np.zeros(m.shape)
v[m] = rng.standard_normal(m.sum())
beda = A @ v[m] + lap_potong(v, m, th, [0.0] * 4, h)[m]
print(f"matriks vs np.roll: {np.abs(beda).max() * h**2:.0e}, "
      f"simetri: {abs(A - A.T).max():.0e}")

Ns = np.array([20, 40, 80, 160, 320])
print("satu letak grid (geser 0): galat maksimum -lap u = 1")
print("   N    tangga   orde    potong   orde")
satu = np.array([np.abs(uji(N, 0.0)) for N in Ns])
for j, N in enumerate(Ns):
    s = satu[j, :, 1]
    o = ["  - "] * 2 if j == 0 else [
        f"{v:.2f}" for v in np.log2(satu[j - 1, :, 1] / s)]
    print(f"{N:4d}   {s[0]:.2e}  {o[0]}   {s[1]:.2e}  {o[1]}")

letak = rng.random(12)
Nb = np.array([24, 34, 48, 68, 96, 136, 192])
H = 2.5 / Nb
E = np.array([[uji(N, s) for s in letak] for N in Nb])
print("dua belas letak grid acak: orde dari kemiringan rata-rata")
for k, nama in enumerate(("selaput", "manufaktur", "lambda_1")):
    p = [np.polyfit(np.log(H), np.log(np.abs(E[:, :, j, k]).mean(1)),
                    1)[0] for j in (0, 1)]
    print(f"  {nama:10s}  tangga {p[0]:.2f}   potong {p[1]:.2f}")
geseran = (-E[:, :, 0, 2] / 2 / H[:, None])
print("jari-jari semu 1 + c h dari lambda_1 tangga:")
print("  c =", " ".join(f"{v:.3f}" for v in geseran.mean(1)))

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.4),
                        width_ratios=[1, 1.15])
X, Y, h, jarak, m = lingkaran(24, 0.3)
th = potong(jarak, m)
ax = axs[0]
ax.pcolormesh(X, Y, np.where(m, 1.0, np.nan), cmap="Blues", vmin=0,
              vmax=4, shading="nearest", rasterized=True)
ax.plot(X[m], Y[m], "k.", ms=1.5)
s = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.cos(s), np.sin(s), "C3-", lw=0.8)
for (xp, yp), mt in zip(titik_potong(X, Y, th, h), tetangga(m)):
    ax.plot(xp[m & ~mt], yp[m & ~mt], "C3o", ms=2, mfc="w", mew=0.6)
ax.set(aspect="equal", xlabel="$x$", ylabel="$y$", xlim=(-1.2, 1.2),
       ylim=(-1.2, 1.2), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
ax = axs[1]
for j, (nama, w) in enumerate((("tangga", "C0"), ("terpotong", "C3"))):
    e = E[:, :, j, 1]
    ax.loglog(np.repeat(H, letak.size), e.ravel(), ".", ms=2.5,
              color=w, alpha=0.6)
    ax.loglog(H, e.mean(1), "-", color=w, label=nama)
ax.loglog(H, 0.8 * H, "k:", lw=0.7)
ax.loglog(H, 0.05 * H**2, "k:", lw=0.7)
ax.set(xlabel="$h$", ylabel="galat maksimum",
       xticks=[0.02, 0.05, 0.1], xticklabels=["0.02", "0.05", "0.1"])
ax.minorticks_off()
ax.legend(loc="lower right")
fig.savefig("../gambar/bab20_lingkaran.pdf")
