import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def cermin(u):
    """Putar lalu koreksi: terisolasi pada grid sel."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[0]
    up[-1] = u[-1]
    return um, up

def f_kons(t, u, dx, Dm, Dp, Dj, dDj, lam, s):
    """Konservatif (D u_x)_x - lam u + s."""
    um, up = cermin(u)
    q_kiri = -Dm * (u - um) / dx
    q_kanan = -Dp * (up - u) / dx
    return -(q_kanan - q_kiri) / dx - lam * u + s

def f_luas(t, u, dx, Dm, Dp, Dj, dDj, lam, s):
    """Diperluas D u_xx + D' u_x - lam u + s."""
    um, up = cermin(u)
    return (Dj * (up - 2 * u + um) / dx**2
            + dDj * (up - um) / (2 * dx) - lam * u + s)

L, D0, b, t_akhir = 1.0, 0.1, 2.0, 10.0
D = lambda x: D0 * np.exp(b * x / L)
dD = lambda x: b / L * D(x)
t_eval = np.linspace(0, t_akhir, 201)
kasus = {"difusi saja": (0.0, 0.0), "peluruhan + sumber": (0.5, 1.0)}
hasil = {}
for N in (50, 100, 200):
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    u0 = np.where(x < 0.3, 1.0, 0.0)          # tangga, panas di kiri
    for nama, (lam, s0) in kasus.items():
        s = s0 * np.exp(-50 * (x - 0.7)**2)    # sumber lokal
        m0, s_tot = dx * u0.sum(), dx * s.sum()
        if lam > 0:
            m_ek = (m0 * np.exp(-lam * t_eval)
                    + s_tot / lam * (1 - np.exp(-lam * t_eval)))
        else:
            m_ek = m0 + s_tot * t_eval
        arg = (dx, D(x - dx / 2), D(x + dx / 2), D(x), dD(x), lam, s)
        for bentuk, fn in (("konservatif", f_kons),
                           ("diperluas", f_luas)):
            sol = solve_ivp(fn, (0, t_akhir), u0, method="BDF",
                            t_eval=t_eval, rtol=1e-10, atol=1e-13,
                            args=arg)
            hasil[N, nama, bentuk] = dx * sol.y.sum(axis=0) - m_ek

print("galat neraca massa maks |m_h - m_neraca|, 0 <= t <= 10:")
for nama in kasus:
    print(f"  {nama}:")
    for N in (50, 100, 200):
        e1 = np.abs(hasil[N, nama, "konservatif"]).max()
        e2 = np.abs(hasil[N, nama, "diperluas"]).max()
        print(f"    N = {N:3d}: konservatif {e1:.1e}, "
              f"diperluas {e2:.3e}")

fig, axs = plt.subplots(1, 2, sharey=True)
for ax, nama in zip(axs, kasus):
    for N in (50, 100, 200):
        ax.semilogy(t_eval[1:],
                    np.abs(hasil[N, nama, "diperluas"][1:]),
                    label=f"diperluas, $N={N}$")
    ax.semilogy(t_eval[1:],
                np.abs(hasil[100, nama, "konservatif"][1:]) + 1e-17,
                "k", lw=0.8, label="konservatif, $N=100$")
    ax.set(xlabel="$t$", title=nama, ylim=(1e-17, 1e-1))
axs[0].set_ylabel("$|m_h-m_{\\mathrm{neraca}}|$")
axs[1].legend(fontsize=7, loc="lower right")
fig.savefig("../gambar/bab07_massa.pdf")
