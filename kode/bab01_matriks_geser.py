import numpy as np

# Vektor kecil dengan entri yang mudah dikenali
u = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
I = np.eye(5)

# Matriks geser S: kita putar baris-baris I satu langkah ke atas
S = np.roll(I, -1, axis=0)
print(S.astype(int))

# np.roll(u, -1) = S u  dan  np.roll(u, 1) = S^T u
print(np.roll(u, -1), S @ u)
print(np.roll(u, 1), S.T @ u)
print(np.array_equal(S @ u, np.roll(u, -1)),
      np.array_equal(S.T @ u, np.roll(u, 1)))

# Matriks turunan kedua periodik (tanpa 1/dx^2)
A = S - 2 * I + S.T
print(A.astype(int))
print(np.array_equal(A @ u,
                     np.roll(u, -1) - 2 * u + np.roll(u, 1)))
