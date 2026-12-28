import numpy as np
from scipy import sparse
from scipy.sparse.linalg import (LinearOperator, eigsh, splu,
                                 ArpackNoConvergence)
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def balok(u, dx, jenis):
    """u_xxxx dengan u = 0 di ujung; simpan x_1, ..., x_{N-1}.

    jenis "uxx0": u_xx = 0 di ujung, "ux0": u_x = 0 di ujung."""
    tanda = -1.0 if jenis == "uxx0" else 1.0
    umm = np.roll(u, 2)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    upp = np.roll(u, -2)
    um[0] = 0.0                   # u_0 = 0
    umm[1] = 0.0                  # u_0 untuk j = 2
    umm[0] = tanda * u[0]         # ghost u_{-1}
    up[-1] = 0.0                  # u_N = 0
    upp[-2] = 0.0                 # u_N untuk j = N - 2
    upp[-1] = tanda * u[-1]       # ghost u_{N+1}
    return (upp - 4 * up + 6 * u - 4 * um + umm) / dx**4

def matriks_balok(n, dx, jenis):
    """Matriks lima diagonal yang sama dengan balok() (eq 10.6)."""
    tanda = -1.0 if jenis == "uxx0" else 1.0
    d0 = np.full(n, 6.0)
    d0[[0, -1]] += tanda
    pita = [1.0, -4.0, d0, -4.0, 1.0]
    return sparse.diags(pita, [-2, -1, 0, 1, 2], shape=(n, n)) / dx**4

def awal(n):
    """Vektor awal ARPACK yang tetap supaya hasil deterministik."""
    return np.random.default_rng(0).random(n)

def mode_balok(N, L, jenis, k):
    """k nilai eigen terkecil u_xxxx = lambda u (shift-invert, 0)."""
    dx = L / N
    n = N - 1
    A = LinearOperator((n, n), dtype=float,
                       matvec=lambda v: balok(v, dx, jenis))
    lu = splu(matriks_balok(n, dx, jenis).tocsc())
    Op = LinearOperator((n, n), dtype=float, matvec=lu.solve)
    lam, V = eigsh(A, k=k, sigma=0.0, OPinv=Op, v0=awal(n))
    urut = np.argsort(lam)
    return lam[urut], V[:, urut] / np.sqrt(dx)

def akar_ux0(n_akar):
    """Akar z_n dari cos z cosh z = 1 (kondisi batas u = u_x = 0)."""
    g = lambda z: np.cos(z) - 1 / np.cosh(z)
    return np.array([brentq(g, (n + 0.3) * np.pi, (n + 0.7) * np.pi)
                     for n in range(1, n_akar + 1)])

def mode_ux0(x, z, L):
    """Fungsi mode kasus u = u_x = 0, normalisasi int phi^2 = L."""
    b = z / L
    s = (np.cosh(z) - np.cos(z)) / (np.sinh(z) - np.sin(z))
    r = (np.cos(z) - np.sin(z) - np.exp(-z)) / (np.sinh(z) - np.sin(z))
    return (0.5 * r * np.exp(b * x) + 0.5 * (1 + s) * np.exp(-b * x)
            - np.cos(b * x) + s * np.sin(b * x))

L, k = 1.0, 4
z = akar_ux0(k)
for N in (50, 100):
    dx, hit = L / N, [0]
    def matvec(v):
        hit[0] += 1
        return balok(v, dx, "ux0")
    A = LinearOperator((N - 1, N - 1), dtype=float, matvec=matvec)
    try:
        lam = eigsh(A, k=k, which="SM", v0=awal(N - 1),
                    return_eigenvectors=False)
        print(f"N = {N}: SM selesai, {hit[0]} matvec,"
              f" lambda_1 = {lam.min():.2f}")
    except ArpackNoConvergence as galat:
        print(f"N = {N}: SM gagal setelah {hit[0]} matvec,"
              f" {len(galat.eigenvalues)} nilai eigen konvergen")

n = 199
v = np.random.default_rng(1).standard_normal(n)
for jenis in ("uxx0", "ux0"):
    Am = matriks_balok(n, L / 200, jenis)
    beda = np.abs(balok(v, L / 200, jenis) - Am @ v).max()
    print(f"periksa {jenis}: |balok(v) - A v| / |A v| = "
          f"{beda / np.abs(Am @ v).max():.1e}")

print("\ngalat relatif lambda_1 (lambda = omega^2 / kappa)")
print("      N   (a) kontinu  (a) diskret  (b) kontinu   |phi_1 - eksak|")
Ns = 50 * 2**np.arange(9)
tabel = []
for N in Ns:
    dx = L / N
    x = np.arange(1, N) * dx
    lam_a, _ = mode_balok(N, L, "uxx0", k)
    lam_b, V = mode_balok(N, L, "ux0", k)
    diskret = (4 / dx**2 * np.sin(np.pi * dx / (2 * L))**2)**2
    e = [abs(lam_a[0] / (np.pi / L)**4 - 1),
         abs(lam_a[0] / diskret - 1),
         abs(lam_b[0] / (z[0] / L)**4 - 1)]
    phi = mode_ux0(x, z[0], L)
    v1 = V[:, 0] * np.sign(V[:, 0] @ phi)
    e.append(np.abs(v1 - phi).max())
    tabel.append(e)
    print(f"  {N:5d}    {e[0]:.2e}     {e[1]:.2e}     {e[2]:.2e}"
          f"       {e[3]:.2e}")
tabel = np.array(tabel)
print("orde (b) N = 50 -> 400:",
      np.round(np.log2(tabel[:3, 2] / tabel[1:4, 2]), 2))

N = 200
x = np.arange(1, N) * L / N
lam_b, V = mode_balok(N, L, "ux0", k)
omega = np.sqrt(lam_b)
print(f"\nN = 200, (b): omega_n = {np.round(omega, 3)}")
print(f"rasio omega_n / omega_1 = {np.round(omega / omega[0], 4)}")
print(f"|V^T V dx - I| maks = "
      f"{np.abs(V.T @ V * (L / N) - np.eye(k)).max():.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2)
xh = np.linspace(0, L, 401)
for j in range(k):
    phi = mode_ux0(xh, z[j], L)
    v1 = V[:, j] * np.sign(V[:, j] @ mode_ux0(x, z[j], L))
    ax1.plot(xh, phi, color=f"C{j}", lw=0.7)
    ax1.plot(x[::8], v1[::8], "o", color=f"C{j}", ms=1.8)
ax1.set_xlabel("$x$")
ax1.set_ylabel(r"$\varphi_n(x)$, kasus (b)")
ax2.loglog(Ns, tabel[:, 0], "o-", ms=3, label="(a) thd kontinu")
ax2.loglog(Ns, tabel[:, 1], "s--", ms=3, label="(a) thd diskret")
ax2.loglog(Ns, tabel[:, 2], "^-", ms=3, label="(b) thd kontinu")
eps = np.finfo(float).eps
ax2.loglog(Ns, eps * 16 * Ns**4 / np.pi**4, "k:",
           label=r"$\epsilon\,\kappa(\mathbf{A})$")
ax2.set_ylim(1e-13, 1e0)
ax2.set_xlabel("$N$")
ax2.set_ylabel(r"galat relatif $\lambda_1$")
ax2.legend(loc="upper left", fontsize=6)
fig.savefig("../gambar/bab14_balok.pdf")
