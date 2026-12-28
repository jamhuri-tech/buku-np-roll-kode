import numpy as np
from scipy.optimize import root, newton_krylov, brentq
from scipy.optimize import NoConvergence
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, splu
import matplotlib.pyplot as plt

def residu(u, dx, lam):
    """F(u) = u_xx + lam e^u, Dirichlet u(0) = u(1) = 0."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0
    up[-1] = 0.0
    return (um - 2 * u + up) / dx**2 + lam * np.exp(u)

def residu_amp(y, dx, j, mu):
    """Sistem diperluas: y = [u, lam], syarat tambahan u_j = mu."""
    u, lam = y[:-1], y[-1]
    return np.append(residu(u, dx, lam), u[j] - mu)

def prakondisi(n, dx, tambah=0):
    """M = (u_xx)^{-1} lewat LU tridiagonal; tambah entri identitas."""
    A = sparse.diags([1, -2, 1], [-1, 0, 1], shape=(n, n)) / dx**2
    lu = splu(A.tocsc())
    m = n + tambah
    return LinearOperator((m, m), dtype=float,
                          matvec=lambda v: np.append(lu.solve(v[:n]),
                                                     v[n:]))

def lam_dari(theta):
    """lambda sebagai fungsi parameter theta solusi eksak."""
    return theta**2 / (2 * np.cosh(theta / 4)**2)

def eksak(x, theta):
    """Solusi eksak Bratu 1D dengan parameter theta."""
    return -2 * np.log(np.cosh((x - 0.5) * theta / 2)
                       / np.cosh(theta / 4))

np.seterr(over="ignore")       # e^u boleh meluap pada langkah coba
theta_c = brentq(lambda t: 1 - t / 4 * np.tanh(t / 4), 1, 10)
lam_c = lam_dari(theta_c)
print(f"titik balik eksak: theta_c = {theta_c:.6f}, lam_c = {lam_c:.6f}")

L, lam = 1.0, 1.0
th_bawah = brentq(lambda t: lam_dari(t) - lam, 0.1, theta_c)
th_atas = brentq(lambda t: lam_dari(t) - lam, theta_c, 30)
print(f"lam = 1: theta bawah {th_bawah:.6f}, atas {th_atas:.6f}")
print("   N  cabang  M    nit  nfev   u(1/2)    galat")
for N in (50, 100, 200, 400):
    dx = L / N
    x = np.arange(1, N) * dx
    for nama, tebak, th in (("bawah", 0 * x, th_bawah),
                            ("atas", 4 * np.sin(np.pi * x), th_atas)):
        for pakai in (False, True):
            jo = {"inner_M": prakondisi(N - 1, dx)} if pakai else {}
            sol = root(residu, tebak, args=(dx, lam), method="krylov",
                       options={"fatol": 1e-8, "maxiter": 50,
                                "jac_options": jo})
            g = np.abs(sol.x - eksak(x, th)).max()
            print(f"{N:4d}  {nama:5s}  {'ya' if pakai else '-':3s}"
                  f"{sol.nit:4d}  {sol.nfev:4d}   {sol.x[N // 2 - 1]:.5f}"
                  f"   {g:.2e}")

N = 100
dx = L / N
x = np.arange(1, N) * dx
u = np.zeros(N - 1)
M = prakondisi(N - 1, dx)
lam_terakhir = 0.0
for lam in np.arange(0.25, 4.01, 0.25):
    try:
        u = newton_krylov(lambda v: residu(v, dx, lam), u, f_tol=1e-10,
                          inner_M=M, maxiter=50)
        lam_terakhir = lam
    except (NoConvergence, ValueError):
        print(f"kontinuasi lambda: gagal di lam = {lam:.2f} "
              f"(terakhir berhasil {lam_terakhir:.2f})")
        break

def kontinuasi_amp(N, L, mus):
    """Kontinuasi dalam mu = u(1/2); kembalikan lambda dan profil."""
    dx = L / N
    x = np.arange(1, N) * dx
    j = N // 2 - 1                         # indeks titik x = 1/2
    y = np.append(mus[0] * np.sin(np.pi * x), 1.0)
    M = prakondisi(N - 1, dx, tambah=1)
    lams, profil = [], []
    for mu in mus:
        y = newton_krylov(lambda v: residu_amp(v, dx, j, mu), y,
                          f_tol=1e-9, inner_M=M)
        lams.append(y[-1])
        profil.append(y[:-1].copy())
    return np.array(lams), profil

print("titik balik diskret dari kontinuasi amplitudo:")
galat_lama = None
for Nk in (25, 50, 100, 200):
    mus = np.linspace(1.16, 1.22, 7)
    lams, _ = kontinuasi_amp(Nk, L, mus)
    a2, a1, a0 = np.polyfit(mus, lams, 2)
    lc = a0 - a1**2 / (4 * a2)
    g = abs(lc - lam_c)
    orde = "" if galat_lama is None else \
        f"orde {np.log2(galat_lama / g):.2f}"
    print(f"  N = {Nk:3d}: lam_c {lc:.6f}, mu_c {-a1 / (2 * a2):.4f}"
          f", galat {g:.2e}  {orde}")
    galat_lama = g

mus = np.linspace(0.05, 8.0, 160)
lams, profil = kontinuasi_amp(100, L, mus)
th = np.linspace(0.01, 18, 400)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
axs[0].plot(lam_dari(th), 2 * np.log(np.cosh(th / 4)), "k-", lw=0.6,
            label="eksak")
axs[0].plot(lams[::4], mus[::4], "o", ms=2.5, label="kontinuasi")
axs[0].plot(lam_c, 2 * np.log(np.cosh(theta_c / 4)), "rx")
axs[0].set(xlabel=r"$\lambda$", ylabel=r"$u(1/2)$", xlim=(0, 4))
axs[0].legend(loc="upper left")
xp = np.concatenate([[0], x, [L]])
for mu in (0.5, 1.19, 4.0):
    k = np.argmin(np.abs(mus - mu))
    axs[1].plot(xp, np.concatenate([[0], profil[k], [0]]),
                label=rf"$\lambda={lams[k]:.2f}$")
axs[1].set(xlabel="$x$", ylabel="$u$")
axs[1].legend()
fig.savefig("../gambar/bab13_bratu.pdf")
