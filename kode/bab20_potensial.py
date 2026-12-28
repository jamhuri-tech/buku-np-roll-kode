import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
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

def psi_eksak(X, Y, g):
    """Aliran seragam + dipol + sirkulasi g (searah jarum jam)."""
    r2 = np.maximum(X**2 + Y**2, 1e-12)
    return Y * (1 - 1 / r2) + g / (4 * np.pi) * np.log(r2)

def alir(N, g, mode):
    """psi di [-3, 3]^2 dengan silinder satuan, psi = 0 di silinder."""
    h = 6 / N
    x = -3 + np.arange(N + 1) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    luar = np.maximum(abs(X), abs(Y)) > 3 - h / 2
    jarak = 1 - np.hypot(X, Y)               # negatif di dalam fluida
    m = (jarak < -1e-10) & ~luar
    data = np.where(luar, psi_eksak(X, Y, g), 0.0)
    gb = tetangga(data)
    satu = [np.ones(m.shape)] * 4
    th = satu if mode == "tangga" else [
        np.where(lt, 1.0, t) for t, lt in
        zip(potong(jarak, m), tetangga(luar))]
    A, b = sistem_potong(m, th, gb, h)
    psi = data.copy()
    psi[m] = spsolve(A, b)
    return X, Y, h, m, luar, th, psi

def laju_permukaan(X, Y, h, m, luar, th, psi):
    """Sudut dan laju psi_r di titik potong, dari dua titik fluida."""
    sudut, laju = [], []
    arah = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for j, (dx, dy) in enumerate(arah):
        xb, yb = X + dx * th[j] * h, Y + dy * th[j] * h
        cos = -(dx * xb + dy * yb) / np.hypot(xb, yb)
        ok = m & ~tetangga(m)[j] & ~tetangga(luar)[j] & (cos > 0.7)
        p1, p2 = psi, tetangga(psi)[j ^ 1]       # ^ 1: arah sebaliknya
        t = th[j]
        turun = (p1 * (1 + t) / t - p2 * t / (1 + t)) / h
        sudut.append(np.arctan2(yb, xb)[ok])
        laju.append((turun / cos)[ok])
    return np.concatenate(sudut), np.concatenate(laju)

def gaya(psi, h, c):
    """Gaya (seret, angkat) lewat neraca momentum kotak |x|, |y| = c."""
    a = (np.roll(psi, -1, 1) - np.roll(psi, 1, 1)) / (2 * h)
    b = -(np.roll(psi, -1, 0) - np.roll(psi, 1, 0)) / (2 * h)
    p = -(a**2 + b**2) / 2
    n = (psi.shape[0] - 1) // 2
    k = round(c / h)
    s = slice(n - k, n + k + 1)
    w = np.full(2 * k + 1, h)
    w[[0, -1]] = h / 2
    fx = fy = 0.0
    for e, tanda in ((n + k, 1), (n - k, -1)):
        fx -= tanda * w @ (p[e, s] + a[e, s]**2 + (a * b)[s, e])
        fy -= tanda * w @ (p[s, e] + b[s, e]**2 + (a * b)[e, s])
    return fx, fy

eksak = lambda s, g: 2 * np.sin(s) + g / (2 * np.pi)
print("silinder tanpa sirkulasi: galat maksimum")
print("          psi di grid          laju di permukaan")
print("   N   tangga    terpotong   tangga    terpotong")
lama = None
for N in (30, 60, 120, 240):
    baris = []
    for mode in ("tangga", "terpotong"):
        hasil = alir(N, 0.0, mode)
        X, Y, h, m, luar, th, psi = hasil
        s, q = laju_permukaan(*hasil)
        baris += [np.abs(psi - psi_eksak(X, Y, 0.0))[m].max(),
                  np.abs(q - eksak(s, 0.0)).max()]
    baris = np.array(baris)[[0, 2, 1, 3]]
    print(f"{N:4d}   " + "   ".join(f"{e:.2e}" for e in baris))
    if lama is not None:
        print("orde   " + "       ".join(
            f"{v:.2f}" for v in np.log2(lama / baris)))
    lama = baris

g = 5.0
print(f"sirkulasi g = {g}: gaya dari dua kotak")
print("   N   mode        seret     angkat (c = 1.6)  angkat (c = 2.4)")
for N in (60, 120, 240):
    for mode in ("tangga", "terpotong"):
        X, Y, h, m, luar, th, psi = alir(N, g, mode)
        g1, g2 = gaya(psi, h, 1.6), gaya(psi, h, 2.4)
        print(f"{N:4d}   {mode:9s}  {g1[0]:8.1e}   {g1[1]:8.5f}"
              f"          {g2[1]:8.5f}")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.75),
                        width_ratios=[1, 1, 1.25])
lingkar = np.linspace(0, 2 * np.pi, 200)
for ax, g in zip(axs, (0.0, 5.0)):
    X, Y, h, m, luar, th, psi = alir(120, g, "terpotong")
    ax.contour(X, Y, psi, levels=np.arange(-3.75, 6, 0.3), colors="C0",
               linewidths=0.6, linestyles="-")
    ax.contour(X, Y, np.where(m, psi, np.nan), levels=[0.0],
               colors="C3", linewidths=0.8)
    ax.fill(np.cos(lingkar), np.sin(lingkar), color="0.7", zorder=3)
    ax.set(aspect="equal", xlabel="$x$", xticks=[-2, 0, 2],
           yticks=[-2, 0, 2], xlim=(-2.9, 2.9), ylim=(-2.9, 2.9),
           title=rf"$\gamma={g:g}$")
axs[0].set_ylabel("$y$")
for mode, w in (("tangga", "C0"), ("terpotong", "C3")):
    s, q = laju_permukaan(*alir(60, 0.0, mode))
    axs[2].plot(np.degrees(s), 1 - q**2, "o", ms=1.8, color=w,
                label=mode)
s = np.linspace(-np.pi, np.pi, 300)
axs[2].plot(np.degrees(s), 1 - 4 * np.sin(s)**2, "k-", lw=0.7)
axs[2].set(xlabel=r"$\theta$ (derajat)", ylabel="koefisien tekanan",
           xlim=(0, 180), xticks=[0, 90, 180], ylim=(-5, 3.8))
axs[2].legend(loc="upper center", handletextpad=0.2,
              borderaxespad=0.1)
fig.savefig("../gambar/bab20_potensial.pdf")
