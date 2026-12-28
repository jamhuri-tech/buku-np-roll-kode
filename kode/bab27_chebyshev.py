import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def cheb(n):
    """Titik Chebyshev x_0 = 1, ..., x_n = -1 dan matriks turunannya."""
    j = np.arange(n + 1)
    x = np.sin(np.pi * (n - 2 * j) / (2 * n))    # = cos(pi j / n)
    c = np.where((j == 0) | (j == n), 2.0, 1.0) * (-1.0)**j
    dx = x[:, None] - x + np.eye(n + 1)
    D = np.outer(c, 1 / c) / dx
    return x, D - np.diag(D.sum(axis=1))         # jumlah baris nol

def um(x, t, D):
    """Kepulan Gauss yang menyebar dan bergerak dengan laju 1."""
    s = t + 0.5
    return np.exp(-(x - t + 0.3)**2 / (4 * D * s)) / np.sqrt(s)

def f_cheb(t, u, A, B, D):
    """u_t = -u_x + D u_xx; B mengalikan data batas [u(1), u(-1)]."""
    return A @ u + B @ um(np.array([1.0, -1.0]), t, D)

def f_roll(t, u, x, dx, D):
    """Persamaan yang sama dengan np.roll; titik dalam saja."""
    um1, up = np.roll(u, 1), np.roll(u, -1)
    um1[0], up[-1] = um(-1.0, t, D), um(1.0, t, D)
    return -(up - um1) / (2 * dx) + D * (up - 2 * u + um1) / dx**2

x, D1 = cheb(2)
print("matriks turunan untuk n = 2:")
print(D1)

D, ta = 0.05, 0.5
opsi = dict(method="Radau", rtol=1e-11, atol=1e-13)
print("   n   Chebyshev   np.roll   jarak titik terkecil")
ns, e = (8, 12, 16, 24, 32, 48, 64), []
for n in ns:
    x, D1 = cheb(n)
    P = D * D1 @ D1 - D1
    A, B = P[1:-1, 1:-1], P[1:-1][:, [0, -1]]
    u = solve_ivp(f_cheb, (0, ta), um(x[1:-1], 0, D), args=(A, B, D),
                  jac=A, **opsi).y[:, -1]
    ec = np.abs(u - um(x[1:-1], ta, D)).max()
    dx = 2 / n
    xr = -1 + dx * np.arange(1, n)
    u = solve_ivp(f_roll, (0, ta), um(xr, 0, D), args=(xr, dx, D),
                  **opsi).y[:, -1]
    e.append((ec, np.abs(u - um(xr, ta, D)).max()))
    print(f"{n:4d}   {ec:.1e}     {e[-1][1]:.1e}   {x[0] - x[1]:.4f}"
          f" (seragam {dx:.4f})")

print("jari-jari spektral operator u_xx pada [-1, 1], data nol")
print("   n   Chebyshev   0.048 n^4    np.roll     n^2")
for n in (16, 32, 64):
    D1 = cheb(n)[1]
    r = np.abs(np.linalg.eigvals((D1 @ D1)[1:-1, 1:-1])).max()
    I = np.eye(n - 1)
    T = np.roll(I, 1, 0) + np.roll(I, -1, 0) - 2 * I
    T[0, -1] = T[-1, 0] = 0.0
    q = np.abs(np.linalg.eigvalsh(T * n**2 / 4)).max()
    print(f"{n:4d}   {r:.2e}    {0.048 * n**4:.2e}    {q:.2e}   "
          f"{n**2:.2e}")

# Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.0),
                       width_ratios=(1.15, 1, 0.8))
xh = np.linspace(-1, 1, 400)
x = cheb(24)[0]
for t, w in ((0, "C0"), (ta, "C3")):
    ax[0].plot(xh, um(xh, t, D), w, lw=0.8, label=f"$t={t:g}$")
    ax[0].plot(x, um(x, t, D), w + "o", ms=2)
ax[0].set(xlabel="$x$", title="$n=24$", ylim=(-0.1, 1.75))
ax[0].plot(x, 0 * x - 0.06, "k|", ms=4, mew=0.6)
ax[0].legend()
e = np.array(e)
ax[1].semilogy(ns, e[:, 1], "o-", ms=3, label="np.roll")
ax[1].semilogy(ns, e[:, 0], "s-", ms=3, c="C1", label="Chebyshev")
ax[1].set(xlabel="$n$", title="galat maksimum")
ax[1].legend(loc="upper right", bbox_to_anchor=(1.02, 0.86),
             handlelength=1.2)
ax[2].matshow(np.log10(np.abs(cheb(24)[1]) + 1e-3), cmap="Blues")
ax[2].set(xticks=[], yticks=[], title=r"$\log_{10}|\mathbf{D}|$")
fig.savefig("../gambar/bab27_chebyshev.pdf")
