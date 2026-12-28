import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Grid vertex-centered: x_j = j*dx, j = 0, ..., N; Dirichlet di
# kedua ujung, jadi kita simpan titik dalam x_1, ..., x_{N-1} saja.
L, N, D, t_akhir = 1.0, 100, 0.1, 12.0
dx = L / N
x = np.arange(1, N) * dx
u0 = np.zeros(N - 1)

def g0(t):
    """Suhu permukaan: satu periode per satuan waktu."""
    return np.sin(2 * np.pi * t)

def gL(t):
    """Suhu tetap di kedalaman x = L."""
    return 0.0

def f(t, u, dx, D, g0, gL):
    """u_t = D u_xx dengan Dirichlet bergantung waktu."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = g0(t)                 # Dirichlet kiri
    up[-1] = gL(t)                # Dirichlet kanan
    return D * (up - 2 * u + um) / dx**2

def periodik(x, t, L, D, omega):
    """Solusi periodik eksak untuk u(0,t) = sin(omega t), u(L,t) = 0."""
    kappa = np.sqrt(1j * omega / D)
    w = np.sinh(kappa * (L - x)) / np.sinh(kappa * L)
    return np.imag(np.exp(1j * omega * t) * w)

t_eval = np.linspace(0, t_akhir, 1201)
opsi = dict(method="BDF", rtol=1e-8, atol=1e-10)
sol = solve_ivp(f, (0, t_akhir), u0, t_eval=t_eval, args=(dx, D, g0, gL),
                **opsi)
print("sukses:", sol.success, " nfev:", sol.nfev, " njev:", sol.njev)

# Galat pada periode terakhir, 11 <= t <= 12, untuk tiga grid
print("   N   galat maks (11 <= t <= 12)  orde")
e_lama = None
for n in [50, 100, 200]:
    h = L / n
    xn = np.arange(1, n) * h
    tt = np.linspace(11, 12, 41)
    s = solve_ivp(f, (0, t_akhir), np.zeros(n - 1), t_eval=tt,
                  args=(h, D, g0, gL), **opsi)
    e = max(np.abs(s.y[:, k] - periodik(xn, t, L, D, 2 * np.pi)).max()
            for k, t in enumerate(s.t))
    orde = f"{np.log2(e_lama / e):.2f}" if e_lama else "   -"
    print(f"{n:4d}   {e:.3e}                   {orde}")
    e_lama = e

# Amplitudo pada x = 0.2 dibandingkan exp(-x/delta)
delta = np.sqrt(2 * D / (2 * np.pi))
print(f"kedalaman penetrasi sqrt(2D/omega) = {delta:.4f}")
j = np.argmin(np.abs(x - 0.2))
akhir = sol.t >= 11
amp = sol.y[j, akhir].max()
print(f"amplitudo di x = 0.2: {amp:.4f}  (exp(-x/delta) = "
      f"{np.exp(-0.2 / delta):.4f})")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.15, 1])
xb = np.concatenate([[0.0], x, [L]])           # tambahkan titik batas
pilih = sol.t <= 4
ub = np.vstack([g0(sol.t[pilih]), sol.y[:, pilih],
                np.zeros(pilih.sum())])
pc = ax1.pcolormesh(xb, sol.t[pilih], ub.T, shading="auto",
                    cmap="RdBu_r", vmin=-1, vmax=1, rasterized=True)
fig.colorbar(pc, ax=ax1, label="$u$")
ax1.set(xlabel="$x$", ylabel="$t$", xlim=(0, 0.6))
for fase in [0.0, 0.25, 0.5, 0.75]:
    k = np.argmin(np.abs(sol.t - (11 + fase)))
    ax2.plot(xb, np.concatenate([[g0(sol.t[k])], sol.y[:, k], [0.0]]),
             label=f"$t={sol.t[k]:.2f}$")
amplop = np.exp(-xb / delta)
ax2.plot(xb, amplop, "k--", lw=0.7, label=r"$\pm e^{-x/\delta}$")
ax2.plot(xb, -amplop, "k--", lw=0.7)
ax2.set(xlabel="$x$", ylabel="$u(x,t)$", xlim=(0, 0.6))
ax2.legend(fontsize=7, loc="upper right")
fig.savefig("../gambar/bab04_dirichlet_waktu.pdf")
