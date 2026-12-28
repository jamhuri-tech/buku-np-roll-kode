import numpy as np
from scipy.integrate import solve_ivp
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

def f(t, y, dx, kappa, jenis):
    """Balok u_tt = -kappa u_xxxx sebagai sistem (u, v)."""
    u, v = y.reshape(2, -1)
    return np.concatenate([v, -kappa * balok(u, dx, jenis)])

def frekuensi(dx, n, kappa, jenis):
    """omega_n numerik: akar nilai eigen matriks dari balok()."""
    A = np.column_stack([balok(e, dx, jenis) for e in np.eye(n)])
    return np.sqrt(kappa * np.sort(np.linalg.eigvalsh(A)))

def akar_ux0(n_akar):
    """Akar z_n dari cos z cosh z = 1 (kondisi batas u = u_x = 0)."""
    g = lambda z: np.cos(z) - 1 / np.cosh(z)
    return np.array([brentq(g, (n + 0.3) * np.pi, (n + 0.7) * np.pi)
                     for n in range(1, n_akar + 1)])

L, kappa = 1.0, 1.0
z = akar_ux0(5)
print("akar z_n (u = u_x = 0) =", np.round(z, 6))
eksak = {"uxx0": np.sqrt(kappa) * (np.arange(1, 6) * np.pi / L)**2,
         "ux0": np.sqrt(kappa) * (z / L)**2}
for jenis in ("uxx0", "ux0"):
    print(f"{jenis}: galat relatif omega_n")
    print("    N    n = 1      n = 2      n = 5     orde n = 1")
    lama = None
    for N in (25, 50, 100, 200):
        w = frekuensi(L / N, N - 1, kappa, jenis)[:5]
        e = np.abs(w - eksak[jenis]) / eksak[jenis]
        orde = "" if lama is None else f"{np.log2(lama / e[0]):8.2f}"
        print(f"  {N:3d}  {e[0]:.3e}  {e[1]:.3e}  {e[4]:.3e}{orde}")
        lama = e[0]

N = 50
dx = L / N
w = frekuensi(dx, N - 1, kappa, "uxx0")
n = np.arange(1, N)
rumus = np.sqrt(kappa) * 4 / dx**2 * np.sin(n * np.pi * dx / (2 * L))**2
print(f"uxx0 N = 50: |omega - rumus diskret| maks = "
      f"{np.abs(w - rumus).max():.1e}")
print(f"omega maks: {w[-1]:.0f} (batas 4 sqrt(kappa)/dx^2 = "
      f"{4 * np.sqrt(kappa) / dx**2:.0f})")

def mode_ux0(x, z, L):
    """Fungsi mode kasus u = u_x = 0, normalisasi int phi^2 = L."""
    b = z / L
    s = (np.cosh(z) - np.cos(z)) / (np.sinh(z) - np.sin(z))
    r = (np.cos(z) - np.sin(z) - np.exp(-z)) / (np.sinh(z) - np.sin(z))
    return (0.5 * r * np.exp(b * x) + 0.5 * (1 + s) * np.exp(-b * x)
            - np.cos(b * x) + s * np.sin(b * x))

def deret(x, t, u0, z, kappa, L):
    """Solusi deret mode u = sum a_n phi_n(x) cos(omega_n t)."""
    xh = np.linspace(0, L, 4001)
    hasil = 0.0
    for zn in z:
        a = np.trapezoid(u0(xh) * mode_ux0(xh, zn, L), xh) / L
        omega = np.sqrt(kappa) * (zn / L)**2
        hasil = hasil + a * np.outer(np.cos(omega * t),
                                     mode_ux0(x, zn, L))
    return hasil

u0 = lambda x: 16 * x**2 * (L - x)**2 / L**4
z = akar_ux0(20)
t_eval = np.linspace(0, 0.5, 201)
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t_eval)
print("ux0, u0 = 16 x^2 (1-x)^2: galat terhadap deret mode, t <= 0.5")
print("    N    galat maks   orde   perubahan e_h      nfev")
lama = None
for N in (20, 40, 80):
    dx = L / N
    x = np.arange(1, N) * dx
    y0 = np.concatenate([u0(x), np.zeros(N - 1)])
    sol = solve_ivp(f, (0, 0.5), y0, args=(dx, kappa, "ux0"), **opsi)
    u, v = sol.y[:N - 1], sol.y[N - 1:]
    galat = np.abs(u.T - deret(x, t_eval, u0, z, kappa, L)).max()
    e_h = [0.5 * dx * (v[:, k] @ v[:, k]
                       + kappa * u[:, k] @ balok(u[:, k], dx, "ux0"))
           for k in range(t_eval.size)]
    de = np.abs(np.array(e_h) / e_h[0] - 1).max()
    orde = "     " if lama is None else f"{np.log2(lama / galat):5.2f}"
    print(f"  {N:3d}   {galat:.3e}   {orde}    {de:.1e}"
          f"     {sol.nfev:6d}")
    lama = galat

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
for jenis, tanda, kb in (("uxx0", "o", "(a)"), ("ux0", "s", "(b)")):
    for n_ in (1, 2, 5):
        e = []
        for N in (25, 50, 100, 200):
            w = frekuensi(L / N, N - 1, kappa, jenis)
            e.append(abs(w[n_ - 1] / eksak[jenis][n_ - 1] - 1))
        axs[0].loglog([25, 50, 100, 200], e, tanda + "-", ms=2.5,
                      label=f"{kb}, $n={n_}$")
axs[0].loglog([25, 200], [2e-1, 2e-1 / 64], "k:", lw=0.7)
axs[0].text(80, 2.2e-2, r"$\Delta x^2$")
axs[0].set(xlabel="$N$", ylabel=r"galat relatif $\omega_n$")
axs[0].set_xticks([25, 50, 100, 200], ["25", "50", "100", "200"])
axs[0].minorticks_off()
axs[0].legend(fontsize=6, ncol=2, loc="lower left")
xm = np.argmin(np.abs(x - 0.5))
axs[1].plot(t_eval, deret(x[xm], t_eval, u0, z, kappa, L)[:, 0], "k",
            lw=0.6, label="deret mode")
axs[1].plot(t_eval[::2], u[xm, ::2], "o", ms=1.2, label="numerik")
axs[1].set(xlabel="$t$", ylabel=r"$u(L/2,t)$", ylim=(-1.15, 1.55))
axs[1].legend(loc="upper center", ncol=2)
fig.savefig("../gambar/bab10_balok.pdf")
