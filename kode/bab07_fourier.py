import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D):
    """Ruas kanan sistem PDB: du/dt = D u_xx."""
    return D * uxx(u, dx)

# Grid periodik di [0, 2 pi): bilangan gelombang n = 1, 2, ...
L, N, D = 2 * np.pi, 64, 0.1
dx = L / N
x = np.arange(N) * dx
mode = np.array([1, 4, 16])
u0 = np.sin(mode[:, None] * x).sum(axis=0)

t_eval = np.linspace(0, 2, 41)
sol = solve_ivp(f, (0, 2), u0, method="BDF", t_eval=t_eval,
                rtol=1e-10, atol=1e-12, args=(dx, D))

# Amplitudo mode n dari FFT: u = sum a_n sin(n x) -> |uh_n| = a_n N / 2
uh = np.fft.rfft(sol.y, axis=0)
amp = 2 * np.abs(uh[mode]) / N

print(" n   kontinu D n^2   diskret lambda_n   terukur   t_1/2")
for i, n in enumerate(mode):
    lam_k = D * n**2
    lam_d = 4 * D / dx**2 * np.sin(n * dx / 2)**2
    ok = amp[i] > 1e-6                  # buang derau pembulatan
    laju = -np.polyfit(sol.t[ok], np.log(amp[i][ok]), 1)[0]
    print(f"{n:2d}   {lam_k:12.6f}   {lam_d:15.6f}   {laju:9.6f}"
          f"   {np.log(2) / laju:6.3f}")
n_maks = N // 2
print(f"mode terpendek n = {n_maks}: lambda = 4D/dx^2 = "
      f"{4 * D / dx**2:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.3, 1])
for k in (0, 2, 8, 40):
    ax1.plot(x, sol.y[:, k], label=f"$t={sol.t[k]:g}$")
ax1.set(xlabel="$x$", ylabel="$u$", ylim=(-3, 4.3))
ax1.legend(ncol=2, loc="upper center", fontsize=7)
for i, n in enumerate(mode):
    ax2.semilogy(sol.t, amp[i], label=f"$n={n}$")
    ax2.semilogy(sol.t, np.exp(-D * n**2 * sol.t), "k:", lw=0.8)
ax2.set(xlabel="$t$", ylabel="amplitudo $a_n(t)$", ylim=(1e-3, 2))
ax2.legend(loc="lower left")
fig.savefig("../gambar/bab07_fourier.pdf")
