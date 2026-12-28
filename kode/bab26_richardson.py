import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

def torsi(N, sudut):
    """Integral u di kotak 2 x 2 tanpa pojok x > sudut, y > sudut.

    -lap u = 1 dan u = 0 di tepi; grid sel dengan N x N sel.
    """
    h = 2 / N
    x = (np.arange(N) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    aktif = (X < sudut) | (Y < sudut)
    idx = np.where(aktif, np.cumsum(aktif).reshape(N, N) - 1, -1)
    n = aktif.sum()
    diag, baris, kolom = np.full((N, N), 4.0), [], []
    for a in range(2):
        for geser in (1, -1):
            j = np.roll(idx, geser, axis=a)
            np.moveaxis(j, a, 0)[0 if geser == 1 else -1] = -1
            diag += j < 0                    # dinding: ghost = -u
            ada = aktif & (j >= 0)
            baris.append(idx[ada])
            kolom.append(j[ada])
    baris, kolom = np.concatenate(baris), np.concatenate(kolom)
    A = (sparse.diags(diag[aktif])
         - sparse.csr_matrix((np.ones(baris.size), (baris, kolom)),
                             shape=(n, n)))
    u = spsolve(A.tocsc(), np.full(n, h**2))
    return u.sum() * h**2

def gci(g1, g2, g3, r=2.0, fs=1.25):
    """Orde teramati, ekstrapolasi, dan GCI; g3 grid paling halus."""
    rasio = (g1 - g2) / (g2 - g3)
    if rasio <= 1:
        return np.nan, np.nan, np.nan
    p = np.log(rasio) / np.log(r)
    koreksi = (g3 - g2) / (r**p - 1)
    return p, g3 + koreksi, fs * abs(koreksi)

def deret_kotak(n=400):
    """Integral u untuk kotak 2 x 2 utuh: deret sinus ganda."""
    m = np.arange(1, n, 2) * np.pi / 2
    M, K = np.meshgrid(m, m)
    return (16 / (M * K)**2 / (M**2 + K**2)).sum()

def cetak(nama, a, acuan):
    """Tabel orde, GCI, dan galat sebenarnya di grid terhalus."""
    print(f"{nama}: integral u pada N", *ukuran[:len(a)])
    print("   ", "  ".join(f"{q:.6f}" for q in a),
          f"  acuan {acuan:.6f}")
    for i in range(len(a) - 2):
        p, ekstra, bar = gci(*a[i:i + 3])
        dua = 1.25 * abs(a[i + 2] - a[i + 1]) / 3          # p = 2
        print(f" {ukuran[i]:2d}-{ukuran[i + 2]:3d}  p {p:4.2f}"
              f"  batas {ekstra:.6f}  GCI {bar:.1e}"
              f" (p = 2: {dua:.1e})"
              f"  galat {abs(a[i + 2] - acuan):.1e}")

ukuran = (16, 32, 64, 128, 256)
h = 2 / np.array(ukuran)

# 1) Kotak utuh: nilai eksaknya ada
kotak = [torsi(N, 2.0) for N in ukuran]
cetak("kotak", kotak, deret_kotak())

# 2) Domain L: sudut masuk; acuan dari q + a h^(4/3) + b h^2 + c h^(8/3)
siku = [torsi(N, 1.0) for N in ukuran]
B = np.stack([h**p for p in (0, 4 / 3, 2, 8 / 3)], axis=1)
acuan_L = np.linalg.solve(B[1:], siku[1:])[0]
cek = np.linalg.solve(B[:4], siku[:4])[0]
cetak("L", siku, acuan_L)
print(f"  acuan dari empat grid lain: {cek:.6f}")

# 3) Dinding yang tidak jatuh di tepi sel
geser = [torsi(N, 1.13) for N in ukuran]
cetak("L dengan dinding di 1.13", geser[:4], torsi(400, 1.13))
pusat = [(np.arange(N) + 0.5) * 2 / N for N in ukuran]
dinding = [x[x < 1.13][-1] + 1 / N for x, N in zip(pusat, ukuran)]
print("  letak dinding di grid:", *[f"{q:.4f}" for q in dinding])
print(f"  N = 256: {geser[4]:.6f}")

# 4) Gambar
fig, ax = plt.subplots(1, 2, figsize=(4.843, 2.3))
for a, acuan, nama, warna in ((kotak, deret_kotak(), "kotak", "C0"),
                              (siku, acuan_L, "L", "C3")):
    galat = np.abs(np.array(a) - acuan)
    bar = [gci(*a[i:i + 3])[2] for i in range(3)]
    ax[0].loglog(ukuran, galat, "o-", ms=3, color=warna,
                 label=f"galat, {nama}")
    ax[0].loglog(ukuran[2:], bar, "_", ms=9, mew=1.4, color=warna,
                 label=f"GCI, {nama}")
ax[0].set(xlabel="$N$", title="galat dan GCI", xticks=ukuran,
          xticklabels=ukuran)
ax[0].minorticks_off()
ax[0].legend(loc="lower left")
ax[1].semilogx(ukuran, geser, "o-", ms=3)
bar = gci(*geser[1:4])
ax[1].errorbar([128], [bar[1]], yerr=bar[2], fmt="s", ms=3,
               color="C1", capsize=3, label="ekstrapolasi dan GCI")
ax[1].axhline(torsi(400, 1.13), color="k", lw=0.8, ls=":",
              label="dinding tepat di 1.13")
ax[1].set(xlabel="$N$", title="dinding di 1.13, integral $u$",
          xticks=ukuran, xticklabels=ukuran, xlim=(13, 320),
          ylim=(0.2805, 0.2965))
ax[1].minorticks_off()
ax[1].legend(loc="upper right")
fig.savefig("../gambar/bab26_richardson.pdf")
