import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.ndimage import map_coordinates
from scipy.special import hankel1, jv
import matplotlib.pyplot as plt

def tetangga(w):
    """[kiri, kanan, bawah, atas] dengan np.roll."""
    return [np.roll(w, s, axis=a) for a in (0, 1) for s in (1, -1)]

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

def matriks_9warna(op, nx, ny):
    """Matriks sparse operator linier 9 titik dari 9 penerapan op."""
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

def hamburan(X, Y, kap, n=30):
    """Medan hambur eksak silinder satuan dengan u = 0 di r = 1."""
    r = np.maximum(np.hypot(X, Y), 1.0)
    s = np.arctan2(Y, X)
    v = np.zeros(r.shape, dtype=complex)
    for q in range(-n, n + 1):
        v -= 1j**q * jv(q, kap) / hankel1(q, kap) \
            * hankel1(q, kap * r) * np.exp(1j * q * s)
    return v

def hambur(ppg, mode, kap, l=5.0, lapis=2.0):
    """v dari lap v + kap2 v = 0, v = -u_datang di silinder.

    ppg: titik per panjang gelombang. Lapisan penyerap selebar lapis
    di keempat sisi; di luar kotak v = 0.
    """
    h = 2 * np.pi / kap / ppg
    n = round(l / h)
    x = np.arange(-n, n + 1) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    luar = np.maximum(abs(X), abs(Y)) > l - h / 2
    jarak = 1 - np.hypot(X, Y)
    m = (jarak < -1e-10) & ~luar
    th = [np.ones(m.shape)] * 4 if mode == "tangga" else [
        np.where(lt, 1.0, t) for t, lt in
        zip(potong(jarak, m), tetangga(luar))]
    gb = [np.where(lt, 0.0, -np.exp(1j * kap * (X + dx * t * h)))
          for lt, dx, t in zip(tetangga(luar), (-1, 1, 0, 0), th)]
    d = np.maximum(abs(X), abs(Y)) - (l - lapis)
    serap = 3j * (np.clip(d, 0, None) / lapis)**3
    kap2 = kap**2 * (1 - (kap * h)**2 / 16) * (1 + serap)
    nol = [0.0] * 4
    A = matriks_9warna(lambda v: lap_potong(v, m, th, nol, h), *m.shape)
    aktif = np.flatnonzero(m.ravel())
    A = A[aktif][:, aktif] + sparse.diags(kap2[m])
    b = -lap_potong(np.zeros(m.shape, dtype=complex), m, th, gb, h)[m]
    lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A",
              diag_pivot_thresh=0.01, options=dict(SymmetricMode=True))
    v = np.zeros(m.shape, dtype=complex)
    v[m] = lu.solve(b)
    return X, Y, m, v

kap = 2 * np.pi
print("silinder r = 1, panjang gelombang 1: galat relatif medan hambur")
print("  titik/panjang gelombang   tangga    terpotong")
for ppg in (8, 12, 16, 24):
    e = []
    for mode in ("tangga", "terpotong"):
        X, Y, m, v = hambur(ppg, mode, kap)
        uji = m & (np.maximum(abs(X), abs(Y)) < 2.9)
        ref = hamburan(X[uji], Y[uji], kap)
        e.append(np.linalg.norm(v[uji] - ref) / np.linalg.norm(ref))
    print(f"  {ppg:12d}              {e[0]:.4f}    {e[1]:.4f}")

u = np.where(m, np.exp(1j * kap * X) + v, np.nan)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.35),
                        width_ratios=[1, 1.05])
s = np.linspace(0, 2 * np.pi, 361)
pc = axs[0].pcolormesh(X, Y, u.real, cmap="RdBu_r", vmin=-2, vmax=2,
                       shading="nearest", rasterized=True)
axs[0].fill(np.cos(s), np.sin(s), color="0.6")
axs[0].plot(2 * np.cos(s), 2 * np.sin(s), "k--", lw=0.5)
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
           xlim=(-3, 3), ylim=(-3, 3))
xx, yy = 2 * np.cos(s), 2 * np.sin(s)
axs[1].plot(np.degrees(s), np.abs(np.exp(1j * kap * xx)
                                  + hamburan(xx, yy, kap)), "k-", lw=0.8,
            label="deret")
for mode, w in (("tangga", "C0"), ("terpotong", "C3")):
    X, Y, m, v = hambur(12, mode, kap)
    j = slice(0, 181, 5)
    letak = np.array([xx[j], yy[j]]) / (X[1, 0] - X[0, 0]) \
        + (X.shape[0] - 1) / 2                # nomor baris dan kolom
    vv = map_coordinates(v, letak, order=3)
    axs[1].plot(np.degrees(s[j]), np.abs(np.exp(1j * kap * xx[j]) + vv),
                "o", ms=2.2, color=w, label=mode)
axs[1].set(xlim=(0, 180), xticks=[0, 90, 180], ylim=(0, 2.6),
           xlabel=r"$\theta$ (derajat)", ylabel="$|u|$ di $r=2$")
axs[1].legend(loc="upper left", ncols=3, handlelength=1,
              columnspacing=0.8, handletextpad=0.3)
fig.savefig("../gambar/bab20_hamburan.pdf")
