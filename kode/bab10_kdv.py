import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def uxxx(u, dx):
    """Turunan ketiga central difference orde 2, periodik."""
    return (np.roll(u, -2) - 2 * np.roll(u, -1)
            + 2 * np.roll(u, 1) - np.roll(u, 2)) / (2 * dx**3)

def f(t, u, dx):
    """KdV u_t = -6 u u_x - u_xxx; u u_x bentuk Zabusky--Kruskal."""
    rata = (np.roll(u, -1) + u + np.roll(u, 1)) / 3
    return -6 * rata * ux(u, dx) - uxxx(u, dx)

def f_naif(t, u, dx):
    """KdV dengan u u_x langsung (tidak menjaga momentum diskret)."""
    return -6 * u * ux(u, dx) - uxxx(u, dx)

def soliton(x, t, c, x0, L):
    """Soliton (c/2) sech^2(sqrt(c) (x - c t - x0) / 2), periodik."""
    s = (x - c * t - x0 + L / 2) % L - L / 2
    return 0.5 * c / np.cosh(0.5 * np.sqrt(c) * s)**2

def invarian(u, dx):
    """Massa, momentum, dan energi diskret (periodik)."""
    d = (np.roll(u, -1) - u) / dx
    return np.array([dx * u.sum(), dx * (u @ u),
                     dx * np.sum(u**3 - 0.5 * d**2)])

L, c, x0, t_akhir = 40.0, 1.0, 10.0, 10.0
eksak = np.array([2 * c**0.5, 2 / 3 * c**1.5, c**2.5 / 5])
print("invarian eksak (massa, momentum, energi):", np.round(eksak, 6))
opsi = dict(method="DOP853", rtol=1e-9, atol=1e-11)
print("    N   galat maks   orde     dmassa    dmomen    denergi    nfev")
lama = None
for N in (100, 200, 400):
    dx = L / N
    x = np.arange(N) * dx
    sol = solve_ivp(f, (0, t_akhir), soliton(x, 0, c, x0, L),
                    args=(dx,), **opsi)
    u = sol.y[:, -1]
    galat = np.abs(u - soliton(x, t_akhir, c, x0, L)).max()
    d = invarian(u, dx) - invarian(sol.y[:, 0], dx)
    orde = "     " if lama is None else f"{np.log2(lama / galat):5.2f}"
    print(f"  {N:3d}   {galat:.3e}   {orde}  {d[0]:9.1e} {d[1]:9.1e}"
          f"  {d[2]:9.1e}  {sol.nfev:6d}")
    lama = galat
print("invarian diskret N = 400, t = 0:",
      np.round(invarian(sol.y[:, 0], dx), 6))

N = 200
dx = L / N
x = np.arange(N) * dx
for nama, rhs in (("Zabusky-Kruskal", f), ("naif", f_naif)):
    s = solve_ivp(rhs, (0, 100), soliton(x, 0, c, x0, L), args=(dx,),
                  **opsi)
    d = invarian(s.y[:, -1], dx) - invarian(s.y[:, 0], dx)
    print(f"N = 200, t = 100, {nama:15s}: dmomentum = {d[1]:9.1e}")

N = 400
dx = L / N
x = np.arange(N) * dx
t_eval = np.linspace(0, 40, 401)
sol = solve_ivp(f, (0, 40), soliton(x, 0, c, x0, L), args=(dx,),
                t_eval=t_eval, **opsi)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
for k, t in enumerate((0, 8, 16, 24)):
    i = np.searchsorted(t_eval, t)
    axs[0].plot(x[::4], sol.y[::4, i], "o", ms=1.2, color=f"C{k}")
    axs[0].plot(x, soliton(x, t, c, x0, L), lw=0.6, color=f"C{k}",
                label=f"$t={t}$")
axs[0].set(xlabel="$x$", ylabel="$u$", xlim=(0, L), ylim=(-0.02, 0.7))
axs[0].legend(loc="upper center", ncol=4, handlelength=1.0,
              columnspacing=0.8)
inv = np.array([invarian(sol.y[:, k], dx) for k in range(t_eval.size)])
nama = ["massa", "momentum", "energi"]
for j in range(3):
    axs[1].semilogy(t_eval[1:], np.abs(inv[1:, j] / inv[0, j] - 1)
                    + 1e-17, lw=0.8, label=nama[j])
axs[1].set(xlabel="$t$", ylabel="perubahan relatif", ylim=(1e-16, 1e2))
axs[1].legend(loc="upper center", ncol=3, handlelength=1.0,
              columnspacing=0.8)
fig.savefig("../gambar/bab10_kdv.pdf")
