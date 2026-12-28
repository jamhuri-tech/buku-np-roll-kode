import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib.pyplot as plt

def lap_roll(u, c):
    """Laplacian 7 titik periodik; c[a] = 1 / h[a]**2."""
    d = np.zeros_like(u)
    for a in range(3):
        um, up = np.roll(u, 1, axis=a), np.roll(u, -1, axis=a)
        d += (um - 2 * u + up) * c[a]
    return d

def iris(a, i, j=None):
    """Indeks yang memilih i:j di sumbu a dan semua di sumbu lain."""
    return (slice(None),) * a + (slice(i, j),)

def lap_iris(u, c):
    """Irisan array: tetangga dijumlahkan tanpa np.roll."""
    d = -2 * sum(c) * u
    for a in range(3):
        d[iris(a, 1)] += c[a] * u[iris(a, 0, -1)]
        d[iris(a, 0, 1)] += c[a] * u[iris(a, -1)]
        d[iris(a, 0, -1)] += c[a] * u[iris(a, 1)]
        d[iris(a, -1)] += c[a] * u[iris(a, 0, 1)]
    return d

def tambah(d, w, a):
    """d += tetangga minus + tetangga plus dari w di sumbu a."""
    for ke, dari in (((1, None), (0, -1)), ((0, 1), (-1, None)),
                     ((0, -1), (1, None)), ((-1, None), (0, 1))):
        x = d[iris(a, *ke)]
        np.add(x, w[iris(a, *dari)], out=x)

def lap_out(u, c, d, w):
    """Irisan dengan out=; d hasil, w array kerja, keduanya disiapkan."""
    np.multiply(u, -2 * sum(c), out=d)
    for a in range(3):
        np.multiply(u, c[a], out=w)
        tambah(d, w, a)
    return d

def satu_blok(u, c, d, w, i, j):
    """Isi d[i:j]; w berukuran minimal (j - i, Ny, Nz)."""
    N, b, db, wb = u.shape[0], u[i:j], d[i:j], w[:j - i]
    np.multiply(b, -2 * sum(c), out=db)
    for a in (1, 2):
        np.multiply(b, c[a], out=wb)
        tambah(db, wb, a)
    np.multiply(b, c[0], out=wb)
    np.add(db[1:], wb[:-1], out=db[1:])
    np.add(db[:-1], wb[1:], out=db[:-1])
    db[0] += c[0] * u[i - 1]                  # i = 0: bidang terakhir
    db[-1] += c[0] * u[j % N]

def lap_blok(u, c, d, w, tebal, peta=map):
    """lap_out per blok bidang; w[m] array kerja untuk blok ke-m."""
    N = u.shape[0]
    list(peta(lambda m: satu_blok(u, c, d, w[m % len(w)], m * tebal,
                                  min(N, (m + 1) * tebal)),
              range(-(-N // tebal))))
    return d

# 1) Semua versi harus sama; memori puncak dalam satuan ukuran u
c, N = (1.0, 4.0, 9.0), 64
u = np.random.default_rng(26).standard_normal((N, N, N))
d, w = np.empty_like(u), np.empty_like(u)
wb = np.empty((1, 4, N, N))
acuan = lap_roll(u, c)
versi = {"np.roll": lambda: lap_roll(u, c),
         "irisan": lambda: lap_iris(u, c),
         "irisan, out=": lambda: lap_out(u, c, d, w),
         "blok, out=": lambda: lap_blok(u, c, d, wb, 4)}
print("versi           selisih   memori sementara / ukuran u")
for nama, jalan in versi.items():
    jalan()
    tracemalloc.start()
    hasil = jalan()
    puncak = tracemalloc.get_traced_memory()[1] / u.nbytes
    tracemalloc.stop()
    beda = np.abs(hasil - acuan).max() / np.abs(acuan).max()
    print(f"{nama:14s}  {beda:.0e}   {puncak:6.2f}")

# 2) Waktu per titik (ke stderr, bergantung mesin)
def nanodetik(jalan, n):
    """Median waktu per titik; pemanasan satu kali."""
    jalan()
    waktu = []
    for _ in range(max(7, 6_000_000 // n)):
        w0 = time.perf_counter()
        jalan()
        waktu.append(time.perf_counter() - w0)
    return np.median(waktu) / n * 1e9

ukuran = (16, 32, 64, 128, 256)
nama = list(versi) + ["blok, 4 utas", "satu salinan"]
tabel = np.empty((len(nama), len(ukuran)))
with ThreadPoolExecutor(4) as kolam:
    for j, N in enumerate(ukuran):
        u = np.random.default_rng(26).standard_normal((N, N, N))
        d, w = np.empty_like(u), np.empty_like(u)
        t = max(1, min(N // 4, 2**15 // N**2))  # blok sekitar 256 kB
        wb = np.empty((1, t, N, N))
        w4 = np.empty((-(-N // t), t, N, N))
        baris = list(versi.values())[:3] + [
            lambda: lap_blok(u, c, d, wb, t),
            lambda: lap_blok(u, c, d, w4, t, kolam.map),
            lambda: np.copyto(d, u)]
        tabel[:, j] = [nanodetik(jalan, N**3) for jalan in baris]
print("ns per titik; N =", *ukuran, file=sys.stderr)
for a, b in zip(nama, tabel):
    print(f"{a:14s}", *[f"{q:6.2f}" for q in b], file=sys.stderr)

# 3) Gambar
fig, ax = plt.subplots(figsize=(4.843, 2.4))
for a, b, gaya in zip(nama, tabel, ("o-", "s-", "^-", "v-", "D-", "k:")):
    ax.loglog(ukuran, b, gaya, ms=3.5, label=a)
ax.set(xlabel="$N$", ylabel="nanodetik per titik", xticks=ukuran,
       xticklabels=ukuran)
ax.minorticks_off()
y = (0.2, 1, 5, 10, 20, 50, 100)
ax.set_yticks(y, [f"{q:g}" for q in y])
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.savefig("../gambar/bab26_salinan.pdf")
