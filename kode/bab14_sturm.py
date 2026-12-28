import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from scipy.special import j0, y0
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def sturm(u, dx, pm, pp, q):
    """a(u) = -(p u_x)_x + q u, Dirichlet homogen, titik dalam."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0
    up[-1] = 0.0
    return -(pp * (up - u) - pm * (u - um)) / dx**2 + q * u

def matriks(dx, pm, pp, q):
    """Matriks tridiagonal yang sama dengan sturm()."""
    pita = [-pm[1:], pm + pp + q * dx**2, -pp[:-1]]
    return sparse.diags(pita, [-1, 0, 1]) / dx**2

def awal(n):
    """Vektor awal ARPACK yang tetap supaya hasil deterministik."""
    return np.random.default_rng(0).random(n)

def eigen_sl(N, L, p, q, w, k):
    """k nilai eigen terkecil A u = lambda M u (M = diag w)."""
    dx = L / N
    x = np.arange(1, N) * dx
    pm, pp = p(x - dx / 2), p(x + dx / 2)
    qx, wx = q(x), w(x)
    A = LinearOperator((N - 1, N - 1), dtype=float,
                       matvec=lambda v: sturm(v, dx, pm, pp, qx))
    M = sparse.diags(wx)
    lu = splu(matriks(dx, pm, pp, qx).tocsc())
    Op = LinearOperator(A.shape, dtype=float, matvec=lu.solve)
    lam, V = eigsh(A, k=k, M=M, sigma=0.0, OPinv=Op, v0=awal(N - 1))
    urut = np.argsort(lam)
    return x, lam[urut], V[:, urut] / np.sqrt(dx), wx

def eksak(x, n):
    """Fungsi eigen tali w = (1+x)^-2, normalisasi int w phi^2 = 1."""
    s = np.log1p(x) / np.log(2)
    return np.sqrt(2 / np.log(2) * (1 + x)) * np.sin(n * np.pi * s)

L, k = 1.0, 5
p = lambda x: np.ones_like(x)
q = lambda x: np.zeros_like(x)
w = lambda x: (1 + x)**-2
n = np.arange(1, k + 1)
lam_eksak = 0.25 + (n * np.pi / np.log(2))**2
print("w = (1+x)^-2: lambda_n eksak =", np.round(lam_eksak, 3))
print("    N   galat rel. lambda_1  lambda_5   orde_1  |phi_1 - eksak|")
lama, tabel = None, []
for N in (25, 50, 100, 200, 400):
    x, lam, V, wx = eigen_sl(N, L, p, q, w, k)
    e = np.abs(lam - lam_eksak) / lam_eksak
    v1 = V[:, 0] * np.sign(V[:, 0] @ eksak(x, 1))
    ef = np.abs(v1 - eksak(x, 1)).max()
    orde = "      " if lama is None else f"{np.log2(lama / e[0]):6.2f}"
    print(f"  {N:3d}     {e[0]:.3e}       {e[4]:.3e}  {orde}"
          f"      {ef:.2e}")
    tabel.append(e)
    lama = e[0]

dx = L / N
G = V.T @ (wx[:, None] * V) * dx
print(f"N = 400: |V^T M V dx - I| = {np.abs(G - np.eye(k)).max():.1e},"
      f" |V^T V dx - I| = {np.abs(V.T @ V * dx - np.eye(k)).max():.2f}")
sw = np.sqrt(wx)
pm, pp = p(x - dx / 2), p(x + dx / 2)
B = LinearOperator((N - 1, N - 1), dtype=float,
                   matvec=lambda v: sturm(v / sw, dx, pm, pp, 0) / sw)
lu = splu(matriks(dx, pm, pp, 0 * x).tocsc())
Bi = LinearOperator(B.shape, dtype=float,
                    matvec=lambda v: sw * lu.solve(sw * v))
lam_b = eigsh(B, k=k, sigma=0.0, OPinv=Bi, v0=awal(N - 1),
              return_eigenvectors=False)
print(f"bentuk simetris M^-1/2 A M^-1/2: |beda lambda| = "
      f"{np.abs(np.sort(lam_b) - lam).max():.1e}")
u_ray = eksak(x, 1)
rayleigh = (u_ray @ sturm(u_ray, dx, pm, pp, 0)) / (u_ray @ (wx * u_ray))
print(f"Rayleigh phi_1 eksak: {rayleigh:.6f}, eigsh: {lam[0]:.6f},"
      f" eksak: {lam_eksak[0]:.6f}")

def tekuk(kk):
    """Syarat nilai eigen cincin r = 1..2: J0(k)Y0(2k) - J0(2k)Y0(k)."""
    return j0(kk) * y0(2 * kk) - j0(2 * kk) * y0(kk)

kk = np.linspace(0.5, 17, 3301)
tanda = np.nonzero(np.diff(np.sign(tekuk(kk))))[0]
akar = np.array([brentq(tekuk, kk[i], kk[i + 1]) for i in tanda[:k]])
p2 = lambda x: 1 + x
print("\np = w = 1 + x: lambda_n eksak =", np.round(akar**2, 3))
for N in (50, 100, 200):
    _, lam2, _, _ = eigen_sl(N, L, p2, q, p2, k)
    e = np.abs(lam2 - akar**2) / akar**2
    print(f"  N = {N:3d}: galat relatif lambda_1 = {e[0]:.3e},"
          f" lambda_5 = {e[4]:.3e}")

fig, (ax1, ax2) = plt.subplots(1, 2)
xh = np.linspace(0, L, 2001)
x, lam, V, wx = eigen_sl(100, L, p, q, w, 3)
for j in range(3):
    v1 = V[:, j] * np.sign(V[:, j] @ eksak(x, j + 1))
    ax1.plot(xh, eksak(xh, j + 1), color=f"C{j}", lw=0.7)
    ax1.plot(x[::4], v1[::4], "o", color=f"C{j}", ms=1.8)
ax1.plot(xh, w(xh), "k--", lw=0.7, label="$w(x)$")
ax1.set_xlabel("$x$")
ax1.set_ylabel(r"$\varphi_n(x)$")
ax1.legend(loc="lower left")
tabel = np.array(tabel)
Ns = np.array([25, 50, 100, 200, 400])
for j in (0, 2, 4):
    ax2.loglog(Ns, tabel[:, j], "o-", ms=3, label=f"$n={j + 1}$")
ax2.loglog(Ns, 3 / Ns**2, "k:", label=r"$\propto N^{-2}$")
ax2.set_xlabel("$N$")
ax2.set_ylabel(r"galat relatif $\lambda_n$")
ax2.legend()
fig.savefig("../gambar/bab14_sturm.pdf")
