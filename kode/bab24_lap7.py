import sys
import time
import tracemalloc
import numpy as np

def lap7(u, h):
    """Laplacian 7 titik periodik; h = (hx, hy, hz)."""
    xm, xp = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    ym, yp = np.roll(u, 1, axis=1), np.roll(u, -1, axis=1)
    zm, zp = np.roll(u, 1, axis=2), np.roll(u, -1, axis=2)
    return ((xm - 2 * u + xp) / h[0]**2 + (ym - 2 * u + yp) / h[1]**2
            + (zm - 2 * u + zp) / h[2]**2)

def lap7_hemat(u, h):
    """Sama dengan lap7, tetapi sumbu demi sumbu."""
    d = np.zeros_like(u)
    for axis in range(3):
        e = np.roll(u, 1, axis=axis)
        e += np.roll(u, -1, axis=axis)
        e -= 2 * u
        e /= h[axis]**2
        d += e
    return d

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

# 1) Indeks: tetangga di sumbu x, y, z berjarak ny nz, nz, dan 1
shape = (4, 5, 6)
idx = np.arange(np.prod(shape)).reshape(shape)
print("shape", shape, " idx[1, 2, 3] =", idx[1, 2, 3])
for axis, nama in enumerate("xyz"):
    beda = np.roll(idx, -1, axis=axis)[1, 2, 3] - idx[1, 2, 3]
    print(f"  tetangga plus arah {nama}: r + {beda}")

# 2) Orde: u = exp(sin x + cos 2y + sin z) pada kotak 2pi x pi x 2pi
print("  N     titik   galat maks   orde   sumbu tertukar")
lama = None
for N in (16, 32, 64, 128):
    x, hx = grid_sel(N, 0, 2 * np.pi)
    y, hy = grid_sel(N, 0, np.pi)
    z, hz = grid_sel(N, 0, 2 * np.pi)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij", sparse=True)
    u = np.exp(np.sin(X) + np.cos(2 * Y) + np.sin(Z))
    eksak = u * (np.cos(X)**2 - np.sin(X) + 4 * np.sin(2 * Y)**2
                 - 4 * np.cos(2 * Y) + np.cos(Z)**2 - np.sin(Z))
    e = np.abs(lap7(u, (hx, hy, hz)) - eksak).max()
    s = np.abs(lap7(u.swapaxes(1, 2), (hx, hy, hz))
               - eksak.swapaxes(1, 2)).max()
    orde = "  -  " if lama is None else f"{np.log2(lama / e):5.2f}"
    print(f"{N:4d} {u.size:9d}   {e:.3e}   {orde}   {s:.3e}")
    lama = e

# 3) Jari-jari spektral: papan catur u = (-1)^(i + j + k)
h = (0.1, 0.1, 0.1)
i, j, k = np.indices((8, 8, 8))
u = (-1.0)**(i + j + k)
print("papan catur: lap7(u) / u * h^2 =",
      np.round(np.unique(lap7(u, h) / u) * 0.01, 10))

# 4) Memori puncak, dalam satuan ukuran satu array u
u = np.random.default_rng(1).standard_normal((64, 64, 64))
print("memori puncak / ukuran u:")
for f in (lap7, lap7_hemat):
    tracemalloc.start()
    d = f(u, h)
    puncak = tracemalloc.get_traced_memory()[1] / u.nbytes
    tracemalloc.stop()
    print(f"  {f.__name__:10s} {puncak:4.1f}   selisih "
          f"{np.abs(d - lap7(u, h)).max() * 0.01:.0e}")

# 5) Waktu per titik (ke stderr, bergantung mesin)
for N in (16, 32, 64, 128, 192):
    u = np.random.default_rng(1).standard_normal((N, N, N))
    ulang = max(3, 20_000_000 // N**3)
    teks = f"N={N:3d}"
    for f in (lap7, lap7_hemat):
        waktu = []
        for _ in range(ulang):
            w0 = time.perf_counter()
            f(u, h)
            waktu.append(time.perf_counter() - w0)
        w = np.median(waktu)
        teks += f"  {f.__name__}: {w * 1e3:7.2f} ms"
        teks += f" ({w / N**3 * 1e9:4.1f} ns/titik)"
    print(teks, file=sys.stderr)
