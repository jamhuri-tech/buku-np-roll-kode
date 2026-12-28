import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
import matplotlib.pyplot as plt

def lap_d(u, dx):
    """Laplacian 5 titik, Dirichlet homogen di keempat sisi."""
    xm = np.roll(u, 1, axis=0)
    xp = np.roll(u, -1, axis=0)
    ym = np.roll(u, 1, axis=1)
    yp = np.roll(u, -1, axis=1)
    xm[0, :] = 0.0                # kiri
    xp[-1, :] = 0.0               # kanan
    ym[:, 0] = 0.0                # bawah
    yp[:, -1] = 0.0               # atas
    return (xm + xp + ym + yp - 4 * u) / dx**2

def eigen_persegi(N, L, k):
    """k nilai eigen terkecil -lap u = lambda u di persegi [0, L]^2."""
    dx = L / N
    n = N - 1
    A = LinearOperator((n * n, n * n), dtype=float,
                       matvec=lambda v: -lap_d(v.reshape(n, n), dx)
                       .ravel())
    a1 = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    I = sparse.eye(n)
    Am = (sparse.kron(a1, I) + sparse.kron(I, a1)) / dx**2
    lu = splu(Am.tocsc())
    Op = LinearOperator(A.shape, dtype=float, matvec=lu.solve)
    v0 = np.random.default_rng(0).random(n * n)
    lam, V = eigsh(A, k=k, sigma=0.0, OPinv=Op, v0=v0)
    urut = np.argsort(lam)
    return lam[urut], V[:, urut], A, Am

L, k = 1.0, 6
mn = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1)]
kontinu = np.array([np.pi**2 * (m * m + n * n) for m, n in mn]) / L**2
print("(m, n):", mn)
print("pi^2 (m^2 + n^2) =", np.round(kontinu, 4))
lama = None
for N in (20, 40, 80):
    dx = L / N
    lam, V, A, Am = eigen_persegi(N, L, k)
    s2 = lambda m: np.sin(m * np.pi * dx / (2 * L))**2
    diskret = np.array([4 / dx**2 * (s2(m) + s2(n)) for m, n in mn])
    e = np.abs(lam - kontinu) / kontinu
    orde = "" if lama is None else f", orde {np.log2(lama / e[0]):.2f}"
    print(f"N = {N:2d}: lambda = {np.round(lam, 3)}")
    print(f"        |lambda - diskret| = "
          f"{np.abs(lam - diskret).max():.1e}, galat lambda_1"
          f" = {e[0]:.2e}{orde}")
    lama = e[0]
v = np.random.default_rng(1).standard_normal(A.shape[0])
beda = np.abs(A @ v - Am @ v).max() / np.abs(Am @ v).max()
print(f"periksa matvec: |A v - A_m v| / |A_m v| = {beda:.1e}")
print(f"lambda_2 - lambda_3 = {lam[2] - lam[1]:.1e} (kembar)")

n = N - 1
x = np.arange(1, N) * L / N
fig, axs = plt.subplots(2, 3, figsize=(4.843, 3.2))
for j, ax in enumerate(axs.flat):
    u = V[:, j].reshape(n, n)
    batas = np.abs(u).max()
    ax.pcolormesh(x, x, u.T, cmap="RdBu_r", vmin=-batas, vmax=batas,
                  shading="auto", rasterized=True)
    ax.contour(x, x, u.T, [0.0], colors="k", linewidths=0.6)
    ax.set_title(rf"$\lambda_{j + 1}={lam[j]:.2f}$")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.savefig("../gambar/bab14_laplace2d.pdf")
