import numpy as np

# Grid 1D dan operasi per elemen
L, N = 1.0, 5
dx = L / N
x = np.arange(N) * dx
u = np.sin(2 * np.pi * x)
print("x       :", x)
print("x.shape :", x.shape, " dtype:", x.dtype)
print("u**2    :", np.round(u**2, 4))
print("jumlah  :", round(dx * np.sum(u**2), 12))

# Slicing memberi view; operasi aritmetika memberi array baru
v = u[1:-1]
w = 2 * u
print("view?   :", np.shares_memory(u, v), np.shares_memory(u, w))

# Broadcasting: kolom (3, 1) dan baris (1, 4) menjadi (3, 4)
a = np.array([0.0, 1.0, 2.0])[:, None]
b = np.array([0.0, 10.0, 20.0, 30.0])[None, :]
print("a + b   :\n", a + b)

# meshgrid dengan indexing="ij": X[i, k] = x_i, Y[i, k] = y_k
xg = np.array([0.0, 1.0, 2.0])
yg = np.array([0.0, 0.5, 1.0, 1.5])
X, Y = np.meshgrid(xg, yg, indexing="ij")
print("X.shape :", X.shape)
print("X       :\n", X)
print("Y       :\n", Y)

# ravel: 2D -> 1D (urutan baris), reshape: 1D -> 2D
U = X + Y
r = U.ravel()
print("ravel   :", r)
print("kembali :", np.array_equal(r.reshape(X.shape), U))
print("U[1, 2] =", U[1, 2], " r[1*4 + 2] =", r[1 * 4 + 2])
