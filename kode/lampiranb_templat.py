import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp

def f(t, u, dx, D, r, g0):
    """u_t = D u_xx + r u (1 - u); u(0) = g0(t), terisolasi di L."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = g0(t)                       # Dirichlet, titik x_1..x_N
    up[-1] = u[-2]                      # Neumann nol di x_N
    return D * (um - 2 * u + up) / dx**2 + r * u * (1 - u)

def sampai(t, u, dx, D, r, g0):
    """Nol ketika u di ujung kanan mencapai 1/2."""
    return u[-1] - 0.5
sampai.terminal = True
sampai.direction = 1

def g0(t):
    """Nilai di x = 0: naik mulus dari 0 ke 1."""
    return 1 - np.exp(-5 * t)

def pola(n):
    """jac_sparsity: titik sendiri, kiri, dan kanan."""
    return sparse.diags([1, 1, 1], [-1, 0, 1], shape=(n, n))

def jalankan(N, L=20.0, D=1.0, r=1.0, rtol=1e-8):
    """Satu simulasi; mengembalikan titik grid dan objek sol."""
    dx = L / N
    x = np.arange(1, N + 1) * dx
    sol = solve_ivp(f, (0, 50), np.zeros(N), method="BDF",
                    args=(dx, D, r, g0), jac_sparsity=pola(N),
                    events=sampai, dense_output=True,
                    rtol=rtol, atol=1e-2 * rtol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return x, sol

# Verifikasi: waktu tiba pada empat grid, lalu orde dan ekstrapolasi
tiba = []
for N in (50, 100, 200, 400):
    x, sol = jalankan(N)
    tiba.append(sol.t_events[0][0])
    print(f"N = {N:3d}   langkah {sol.t.size - 1:4d}   "
          f"t tiba = {tiba[-1]:.6f}")
d = np.diff(tiba)
print("orde:", np.round(np.log2(d[:-1] / d[1:]), 2))
print(f"ekstrapolasi: {tiba[-1] + d[-1] / 3:.6f}")
print(f"rtol 1e-10: {jalankan(400, rtol=1e-10)[1].t_events[0][0]:.6f}")
print("u di x = 10 pada t = 4, 5, 6:",
      np.round(sol.sol([4.0, 5.0, 6.0])[x == 10.0][0], 4))
