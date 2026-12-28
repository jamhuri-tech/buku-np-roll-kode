import timeit
import numpy as np

# 1D: shift positif dan negatif
u = np.arange(6)
print("u              :", u)
print("roll(u,  1)    :", np.roll(u, 1))
print("roll(u, -1)    :", np.roll(u, -1))
print("roll(u,  2)    :", np.roll(u, 2))
print("roll(u, -7)    :", np.roll(u, -7))

# 2D: axis=0 menggeser baris, axis=1 menggeser kolom
A = np.arange(12).reshape(3, 4)
print("A              :\n", A)
print("roll(A, 1, 0)  :\n", np.roll(A, 1, axis=0))
print("roll(A, -1, 1) :\n", np.roll(A, -1, axis=1))

# Dua sumbu sekaligus: tetangga diagonal A[i-1, k+1]
B = np.roll(A, shift=(1, -1), axis=(0, 1))
C = np.roll(np.roll(A, 1, axis=0), -1, axis=1)
print("roll(A, (1,-1), (0,1)):\n", B)
print("sama dengan dua roll :", np.array_equal(B, C))

# Tanpa axis: array diratakan dulu, lalu diputar
print("roll(A, 1)     :\n", np.roll(A, 1))

# np.roll selalu membuat salinan baru
R = np.roll(A, 1, axis=0)
print("berbagi memori :", np.shares_memory(A, R))
print("ukuran salinan :", R.nbytes, "byte")

def uxx_roll(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def uxx_iris(u, dx):
    """Turunan kedua yang sama dengan slicing dan array keluaran."""
    d = np.empty_like(u)
    d[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
    d[0] = u[1] - 2 * u[0] + u[-1]
    d[-1] = u[0] - 2 * u[-1] + u[-2]
    return d / dx**2

def kelas(r):
    """Ubah rasio waktu menjadi kelas kasar yang tidak berubah-ubah."""
    if r < 1.5:
        return "kurang dari 1.5"
    return "1.5 sampai 4" if r < 4 else "lebih dari 4"

# Hasil sama; waktu hanya kita laporkan sebagai kelas rasio
for N in [10**3, 10**6]:
    dx = 1.0 / N
    v = np.sin(2 * np.pi * np.arange(N) * dx)
    sama = np.allclose(uxx_roll(v, dx), uxx_iris(v, dx))
    n = 2 * 10**6 // N
    t_r = min(timeit.repeat(lambda: uxx_roll(v, dx), number=n, repeat=7))
    t_i = min(timeit.repeat(lambda: uxx_iris(v, dx), number=n, repeat=7))
    print(f"N = {N:7d}: sama = {sama}, roll/slicing {kelas(t_r / t_i)}")
