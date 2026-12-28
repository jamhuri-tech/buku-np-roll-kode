import numpy as np

# Dua variabel pada grid N = 4: v_j dan w_j
N = 4
v = np.array([10.0, 11.0, 12.0, 13.0])
w = np.array([20.0, 21.0, 22.0, 23.0])

# Menggabungkan: y = [v_0, ..., v_{N-1}, w_0, ..., w_{N-1}]
y = np.concatenate([v, w])
print("y          =", y)

# Memisahkan kembali di dalam f: reshape ke (2, N)
vv, ww = y.reshape(2, N)
print("y.reshape  =", y.reshape(2, N).tolist())
print("vv, ww     =", vv, ww)
print("vv view y? =", np.shares_memory(vv, y))

# np.roll pada sumbu ruang (axis=1) menggeser v dan w sekaligus
print("roll axis=1:", np.roll(y.reshape(2, N), 1, axis=1).tolist())

# Jebakan: roll pada vektor gabungan mencampur v dan w
print("roll y     =", np.roll(y, 1))

# Indeks: v_j ada di y[j], w_j ada di y[N + j]
j = 2
print(f"v_{j} = y[{j}] = {y[j]},  w_{j} = y[{N + j}] = {y[N + j]}")

# Bentuk lain: selang-seling [v_0, w_0, v_1, w_1, ...]
z = np.stack([v, w], axis=1).ravel()
print("selang     =", z)
print("z.reshape  =", z.reshape(N, 2).T.tolist())
