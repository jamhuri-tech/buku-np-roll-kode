import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, nu):
    """Burgers viskos u_t = -(u^2/2)_x + nu u_xx, periodik."""
    return -ux(0.5 * u**2, dx) + nu * uxx(u, dx)

def cole_hopf(x, t, nu, m=8001):
    """Solusi eksak u0 = sin x: rumus integral Cole--Hopf."""
    s = np.linspace(-2 * np.pi, 2 * np.pi, m)     # s = x - y
    hasil = np.empty_like(x)
    for i, xi in enumerate(x):
        g = (1 - np.cos(xi - s) + s**2 / (2 * t)) / (2 * nu)
        w = np.exp(g.min() - g)                   # aman dari luapan
        hasil[i] = (s @ w) / (t * w.sum())
    return hasil

L, nu, t_akhir = 2 * np.pi, 0.02, 2.0
opsi = dict(method="DOP853", rtol=1e-9, atol=1e-11)
print("Burgers viskos nu = 0.02, t = 2: galat terhadap Cole-Hopf")
print("     N    Re_sel   galat maks   orde    dmassa      nfev")
lama = None
for N in (128, 256, 512, 1024):
    dx = L / N
    x = np.arange(N) * dx
    sol = solve_ivp(f, (0, t_akhir), np.sin(x), args=(dx, nu), **opsi)
    u = sol.y[:, -1]
    galat = np.abs(u - cole_hopf(x, t_akhir, nu)).max()
    orde = "     " if lama is None else f"{np.log2(lama / galat):5.2f}"
    print(f"  {N:4d}   {dx / nu:6.2f}   {galat:.3e}   {orde}  "
          f"{dx * u.sum():9.1e}   {sol.nfev:6d}")
    lama = galat
    if N == 128:
        x128, u128 = x, u
ue = cole_hopf(x, t_akhir, nu)
a = ue.max()
print(f"kemiringan |u_x| di x = pi: {abs(ux(ue, dx)[N // 2]):.2f}",
      f"(kejut tunak a^2/(2 nu) = {a**2 / (2 * nu):.2f}, a = {a:.3f})")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
xe = np.linspace(0, L, 2001)
for k, t in enumerate((0.5, 1.0, 2.0, 4.0)):
    axs[0].plot(xe, cole_hopf(xe, t, nu), lw=0.8, color=f"C{k}",
                label=f"$t={t:g}$")
axs[0].set(xlabel="$x$", ylabel="$u$", xlim=(0, L))
axs[0].legend(loc="lower left", ncol=2, handlelength=1.0)
axs[1].plot(xe, cole_hopf(xe, t_akhir, nu), "k", lw=0.6,
            label="Cole--Hopf")
axs[1].plot(x128, u128, "o-", ms=1.5, lw=0.5, color="C3",
            label="$N=128$")
axs[1].plot(x, u, lw=0.8, color="C0", ls="--", label="$N=1024$")
axs[1].set(xlabel="$x$", xlim=(np.pi - 0.5, np.pi + 0.5))
axs[1].legend(loc="upper right")
fig.savefig("../gambar/bab11_viskos.pdf")
