import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# Persamaan panas periodik (sama dengan contoh pertama Bab 1)
L, N, D = 10.0, 200, 0.1
dx = L / N
x = np.arange(N) * dx
u0 = np.exp(-(x - 5.0)**2)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D):
    """Ruas kanan sistem PDB: du/dt = D u_xx."""
    return D * uxx(u, dx)

def puncak_turun(t, u, dx, D):
    """Nol ketika puncak u turun melewati 0.5."""
    return np.max(u) - 0.5

puncak_turun.terminal = True
puncak_turun.direction = -1

def tepi_naik(t, u, dx, D):
    """Nol ketika u di x = 0 naik melewati 0.001."""
    return u[0] - 0.001

tepi_naik.direction = 1

sol = solve_ivp(f, (0, 20), u0, method="BDF", dense_output=True,
                events=[puncak_turun, tepi_naik], args=(dx, D),
                rtol=1e-6, atol=1e-8)
print("status :", sol.status, "| langkah:", len(sol.t) - 1)
print("t akhir:", sol.t[-1])
print("t_events[0] (puncak):", sol.t_events[0])
print("t_events[1] (tepi)  :", sol.t_events[1])
print(f"u maks saat event 0 : {sol.y_events[0][0].max():.8f}")

# Pembanding eksak: puncak 1/sqrt(1+4Dt) = 0.5 di t = 3/(4D);
# u(0,t) dari dua Gauss di x = 5 dan x = -5 (salinan periodik)
t_puncak = 3 / (4 * D)

def tepi_eksak(t, D):
    """u(0, t) eksak dikurangi ambang 0.001."""
    s = 1 + 4 * D * t
    return 2 * np.exp(-25 / s) / np.sqrt(s) - 0.001

t_tepi = brentq(tepi_eksak, 0.1, 7, args=(D,))
print(f"eksak: t_puncak = {t_puncak:.6f}, t_tepi = {t_tepi:.6f}")

# dense_output: sol.sol(t) memberi u di sembarang t dalam [0, t akhir]
tt = np.linspace(0, sol.t[-1], 301)
U = sol.sol(tt)
print("U.shape:", U.shape)
galat = np.max(np.abs(U.max(axis=0) - 1 / np.sqrt(1 + 4 * D * tt)))
print(f"galat maks puncak (interpolan): {galat:.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.plot(tt, U.max(axis=0), label="\\texttt{sol.sol(t)}")
ax1.plot(sol.t, sol.y.max(axis=0), "o", ms=2, label="langkah BDF")
ax1.axhline(0.5, color="gray", lw=0.6, ls=":")
ax1.plot(sol.t_events[0], [0.5], "kx", ms=5, label="event")
ax1.set(xlabel="$t$", ylabel="$\\max_j u_j(t)$")
ax1.legend()
ax2.plot(tt, U[0], label="\\texttt{sol.sol(t)[0]}")
ax2.plot(sol.t, sol.y[0], "o", ms=2)
ax2.axhline(0.001, color="gray", lw=0.6, ls=":")
ax2.plot(sol.t_events[1], [0.001], "kx", ms=5)
ax2.set(xlabel="$t$", ylabel="$u_0(t)$")
fig.savefig("../gambar/bab02_ivp_events.pdf")
