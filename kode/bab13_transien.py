import numpy as np
from scipy.integrate import solve_ivp
from scipy import sparse
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

def f(t, u, dx, km, kp, s, g0, gL):
    """u_t = (k u_x)_x + s, Dirichlet u(0) = g0, u(L) = gL."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = g0
    up[-1] = gL
    q_kiri = -km * (u - um) / dx
    q_kanan = -kp * (up - u) / dx
    return -(q_kanan - q_kiri) / dx + s

def henti(tol):
    """Event yang berhenti saat max |u_t| turun ke tol."""
    def tunak(t, u, *args):
        return np.abs(f(t, u, *args)).max() - tol
    tunak.terminal = True
    return tunak

def eksak(x):
    """Solusi -((1 + x) u')' = 1, u(0) = 0, u(1) = 1."""
    return 2 * np.log(1 + x) / np.log(2) - x

def matriks(dx, km, kp):
    """Matriks A tridiagonal dengan f = b - A u."""
    A = sparse.diags([-km[1:], km + kp, -kp[:-1]], [-1, 0, 1]) / dx**2
    return A.tocsc()

L, N = 1.0, 50
dx = L / N
x = np.arange(1, N) * dx                 # titik dalam x_1..x_{N-1}
km, kp = 1 + (x - dx / 2), 1 + (x + dx / 2)
s, g0, gL = np.ones(N - 1), 0.0, 1.0
pola = sparse.diags([1, 1, 1], [-1, 0, 1], shape=(N - 1, N - 1))
A = matriks(dx, km, kp)
b = s.copy()
b[0] += km[0] * g0 / dx**2
b[-1] += kp[-1] * gL / dx**2
u_bar = spsolve(A, b)                    # keadaan tunak diskret
lam1 = np.linalg.eigvalsh(A.toarray()).min()
print(f"N = {N}: lambda_1 = {lam1:.4f} (pi^2 * 1.5 = "
      f"{1.5 * np.pi**2:.4f})")

print("tol      t_henti   nfev  njev  |u - u_bar|  rasio/tol")
for tol in (1e-3, 1e-5, 1e-7, 1e-9):
    sol = solve_ivp(f, (0, 100), np.zeros(N - 1), method="BDF",
                    args=(dx, km, kp, s, g0, gL), events=henti(tol),
                    jac_sparsity=pola, rtol=1e-6, atol=1e-12)
    g = np.abs(sol.y[:, -1] - u_bar).max()
    print(f"{tol:.0e}  {sol.t[-1]:7.3f}  {sol.nfev:5d}  {sol.njev:4d}"
          f"   {g:.2e}    {g / tol:.3f}")

sol = solve_ivp(f, (0, 5), np.zeros(N - 1), method="RK45",
                args=(dx, km, kp, s, g0, gL), events=henti(1e-5),
                rtol=1e-6, atol=1e-12)
ut = np.abs(f(0, sol.y[:, -1], dx, km, kp, s, g0, gL)).max()
print(f"RK45, tol 1e-5: t_henti {sol.t[-1]:.3f}, nfev {sol.nfev}, "
      f"max|u_t| akhir {ut:.1e}")

print("uji orde terhadap solusi eksak (tol 1e-10):")
galat_lama = None
for Nk in (25, 50, 100, 200):
    dk = L / Nk
    xk = np.arange(1, Nk) * dk
    a = (dk, 1 + xk - dk / 2, 1 + xk + dk / 2, np.ones(Nk - 1),
         g0, gL)
    pk = sparse.diags([1, 1, 1], [-1, 0, 1], shape=(Nk - 1, Nk - 1))
    sk = solve_ivp(f, (0, 100), np.zeros(Nk - 1), method="BDF",
                   args=a, events=henti(1e-10), jac_sparsity=pk,
                   rtol=1e-8, atol=1e-13)
    g = np.abs(sk.y[:, -1] - eksak(xk)).max()
    orde = "" if galat_lama is None else \
        f"orde {np.log2(galat_lama / g):.2f}"
    print(f"  N = {Nk:3d}: galat {g:.3e}  {orde}")
    galat_lama = g

t_eval = np.linspace(0, 12, 241)
sol = solve_ivp(f, (0, 12), np.zeros(N - 1), method="BDF",
                args=(dx, km, kp, s, g0, gL), t_eval=t_eval,
                jac_sparsity=pola, rtol=1e-8, atol=1e-13)
laju = [np.abs(f(0, u, dx, km, kp, s, g0, gL)).max() for u in sol.y.T]
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
xp = np.concatenate([[0], x, [L]])
for t in (0.02, 0.1, 0.3, 12):
    u = sol.y[:, np.searchsorted(t_eval, t)]
    axs[0].plot(xp, np.concatenate([[g0], u, [gL]]), label=f"$t={t}$")
axs[0].plot(xp, eksak(xp), "k--", lw=0.6, label="eksak")
axs[0].set(xlabel="$x$", ylabel="$u$")
axs[0].legend()
axs[1].semilogy(sol.t, laju, label=r"$\max|u_t|$")
axs[1].semilogy(sol.t, laju[20] * np.exp(-lam1 * (sol.t - sol.t[20])),
                "k--", lw=0.6, label=r"$e^{-\lambda_1 t}$")
axs[1].set(xlabel="$t$", ylim=(1e-14, 1e3))
axs[1].legend()
fig.savefig("../gambar/bab13_transien.pdf")
