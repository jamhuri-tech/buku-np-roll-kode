import numpy as np

# Grid: x_j = j*dx, j = 0, ..., N. Kita simpan titik dalam saja,
# x_1, ..., x_{N-1}; nilai batas u(0) = g0 dan u(L) = gL diketahui.
L, N, g0, gL = 1.0, 10, 0.0, 0.0
dx = L / N
x = np.arange(1, N) * dx
u = x * (L - x)          # u_xx = -2 tepat, u(0) = u(L) = 0

def uxx_dirichlet(u, dx, g0, gL):
    """u_xx pada titik dalam; putar lalu koreksi entri batas."""
    um = np.roll(u, 1)       # um[j] = u[j-1]
    up = np.roll(u, -1)      # up[j] = u[j+1]
    um[0] = g0               # tanpa koreksi: um[0] = u[-1]
    up[-1] = gL              # tanpa koreksi: up[-1] = u[0]
    return (up - 2 * u + um) / dx**2

tanpa = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
dengan = uxx_dirichlet(u, dx, g0, gL)
np.set_printoptions(precision=4, suppress=True)
print("tanpa koreksi :", tanpa)
print("dengan koreksi:", dengan)
print(f"galat maks    : {np.max(np.abs(dengan + 2)):.1e}")
