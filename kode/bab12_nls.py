import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx):
    """NLS i u_t + u_xx / 2 + |u|^2 u = 0, jadi u_t = i (...)."""
    return 1j * (0.5 * uxx(u, dx) + np.abs(u)**2 * u)

def invarian(u, dx):
    """Norma, momentum, dan Hamiltonian diskret."""
    d = (np.roll(u, -1) - u) / dx
    ux = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    n = dx * np.sum(np.abs(u)**2)
    p = dx * np.sum(np.imag(np.conj(u) * ux))
    h = dx * np.sum(0.5 * np.abs(d)**2 - 0.5 * np.abs(u)**4)
    return np.array([n, p, h])

def soliton(x, t, eta, c, x0):
    """Soliton terang eta sech(eta (x - x0 - c t)) e^{i(...)}."""
    fase = c * x + 0.5 * (eta**2 - c**2) * t
    return eta / np.cosh(eta * (x - x0 - c * t)) * np.exp(1j * fase)

L, eta, c, x0, t_akhir = 12 * np.pi, 1.0, 1.0, -5.0, 10.0
print(f"soliton eta = {eta}, c = {c}, L = 12 pi, t = 0..{t_akhir:g}")
print(f"teori: norma {2 * eta:.6f}, momentum {2 * eta * c:.6f}, "
      f"Hamiltonian {eta * c**2 - eta**3 / 3:.6f}")
print("   N   galat      orde   nfev    |dn|     |dp|     |dh|")
galat_lama = None
for N in (200, 400, 800, 1600):
    dx = L / N
    x = -L / 2 + np.arange(N) * dx
    u0 = soliton(x, 0, eta, c, x0)
    sol = solve_ivp(f, (0, t_akhir), u0, method="DOP853", args=(dx,),
                    rtol=1e-10, atol=1e-12, t_eval=np.linspace(0, 10, 51))
    galat = np.abs(sol.y[:, -1] - soliton(x, t_akhir, eta, c, x0)).max()
    orde = "    " if galat_lama is None else \
        f"{np.log2(galat_lama / galat):.2f}"
    inv = np.array([invarian(u, dx) for u in sol.y.T])
    dn, dp, dh = np.ptp(inv, axis=0)
    print(f"{N:4d}  {galat:.2e}  {orde}  {sol.nfev:6d}  {dn:.1e}  "
          f"{dp:.1e}  {dh:.1e}")
    galat_lama = galat
print(f"N = 1600, t = 0: n, p, h = {np.round(inv[0], 6)}")

dx = L / 400
x = -L / 2 + np.arange(400) * dx
u0 = soliton(x, 0, eta, c, x0)
print("N = 400, perubahan norma dan h pada t = 0..10 vs rtol")
for rtol in (1e-4, 1e-6, 1e-8):
    sol = solve_ivp(f, (0, t_akhir), u0, method="DOP853", args=(dx,),
                    rtol=rtol, atol=rtol * 1e-2)
    dn, dp, dh = invarian(sol.y[:, -1], dx) - invarian(u0, dx)
    print(f"  rtol {rtol:.0e}: nfev {sol.nfev:5d}, |dn| {abs(dn):.1e}, "
          f"|dh| {abs(dh):.1e}")

t_eval = np.linspace(0, t_akhir, 201)
sol = solve_ivp(f, (0, t_akhir), u0, method="DOP853", args=(dx,),
                rtol=1e-10, atol=1e-12, t_eval=t_eval)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
axs[0].pcolormesh(x, t_eval, np.abs(sol.y.T), shading="auto",
                  rasterized=True)
axs[0].plot(x0 + c * t_eval, t_eval, "w--", lw=0.6)
axs[0].set(xlabel="$x$", ylabel="$t$")
ue = soliton(x, t_akhir, eta, c, x0)
axs[1].plot(x, sol.y[:, -1].real, lw=0.6, label="$\\mathrm{Re}\\,u$")
axs[1].plot(x, sol.y[:, -1].imag, lw=0.6, label="$\\mathrm{Im}\\,u$")
axs[1].plot(x, np.abs(sol.y[:, -1]), "k", label="$|u|$")
axs[1].plot(x, ue.real, "k--", lw=0.5, label="eksak")
axs[1].set(xlabel="$x$", xlim=(0, 10), ylim=(-1.1, 1.4))
axs[1].legend(ncol=2, loc="upper left")
fig.savefig("../gambar/bab12_nls.pdf")
