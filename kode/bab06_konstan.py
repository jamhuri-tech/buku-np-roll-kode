import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux4(u, dx):
    """Turunan pertama central difference orde 4, periodik."""
    return (-np.roll(u, -2) + 8 * np.roll(u, -1)
            - 8 * np.roll(u, 1) + np.roll(u, 2)) / (12 * dx)

def f(t, u, dx, c, lam, s):
    """Ruas kanan u_t = -c u_x - lam u + s(x)."""
    return -c * ux4(u, dx) - lam * u + s

L, N, t_akhir = 10.0, 200, 10.0
dx = L / N
x = np.arange(N) * dx
k = 2 * np.pi / L
u0 = lambda x: np.exp(-2 * (x - 5.0)**2)
s0 = 0.2
sumber = s0 * np.sin(np.pi * x / L)**2           # = s0 (1 - cos kx) / 2

def eksak(x, t, c, lam, s0):
    """Solusi lewat karakteristik: kondisi awal + integral sumber."""
    u = np.exp(-lam * t) * u0((x - c * t) % L)
    if s0 == 0:
        return u
    z = lam + 1j * k * c
    integral = (1 - np.exp(-lam * t)) / lam - np.real(
        np.exp(1j * k * x) * (1 - np.exp(-z * t)) / z)
    return u + s0 / 2 * integral

kasus = [("c = 1", 1.0, 0.0, 0.0), ("c = -0.5", -0.5, 0.0, 0.0),
         ("peluruhan", 1.0, 0.3, 0.0), ("sumber", 1.0, 0.3, s0)]
judul = [r"$c=1$", r"$c=-0.5$", r"$c=1$, $\lambda=0.3$",
         r"$c=1$, $\lambda=0.3$, $s_0=0.2$"]
t_eval = np.linspace(0, t_akhir, 6)
hasil = {}
for nama, c, lam, s in kasus:
    sol = solve_ivp(f, (0, t_akhir), u0(x), t_eval=t_eval,
                    method="DOP853", rtol=1e-8, atol=1e-10,
                    args=(dx, c, lam, sumber if s else 0.0))
    galat = max(np.abs(sol.y[:, n] - eksak(x, t, c, lam, s)).max()
                for n, t in enumerate(sol.t))
    massa = dx * sol.y[:, -1].sum()
    mu_eksak = dx * eksak(x, t_akhir, c, lam, s).sum()
    hasil[nama] = (sol, c, lam, s)
    print(f"{nama:10s}: galat {galat:.2e}, nfev {sol.nfev:4d}, "
          f"massa {massa:.6f} (eksak {mu_eksak:.6f})")

print("uji orde, c = 1, t = t_akhir:")
for Nk in (100, 200, 400):
    xk = np.arange(Nk) * (L / Nk)
    sol = solve_ivp(f, (0, t_akhir), u0(xk), method="DOP853", rtol=1e-10,
                    atol=1e-12, args=(L / Nk, 1.0, 0.0, 0.0))
    g = np.abs(sol.y[:, -1] - eksak(xk, t_akhir, 1.0, 0.0, 0.0)).max()
    print(f"  N = {Nk:3d}: galat {g:.2e}")

fig, axs = plt.subplots(2, 2, sharex=True, figsize=(4.843, 3.4))
for ax, jd, (sol, c, lam, s) in zip(axs.flat, judul, hasil.values()):
    for n, t in enumerate(sol.t[::2]):
        ax.plot(x, sol.y[:, 2 * n], color=f"C{n}", label=f"$t={t:g}$")
        ax.plot(x, eksak(x, t, c, lam, s), "k:", lw=0.8)
    ax.set_title(jd)
for ax in axs[1]:
    ax.set_xlabel("$x$")
for ax in axs[:, 0]:
    ax.set_ylabel("$u$")
axs[0, 0].plot([], [], "k:", lw=0.8, label="eksak")
fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=4,
           loc="outside upper center")
fig.savefig("../gambar/bab06_konstan.pdf")
