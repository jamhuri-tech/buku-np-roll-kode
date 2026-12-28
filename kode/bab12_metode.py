import textwrap
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def hamilton(u, dx, v):
    """Operator h u = -u_xx / 2 + v u (v array real per titik)."""
    return -0.5 * uxx(u, dx) + v * u

def f(t, u, dx, v):
    """Schrodinger i u_t = h u, jadi du/dt = -i h u (u kompleks)."""
    return -1j * hamilton(u, dx, v)

def f_riil(t, y, dx, v):
    """Bentuk riil: y = [a, b], u = a + i b, a' = h b, b' = -h a."""
    a, b = y.reshape(2, -1)
    return np.concatenate([hamilton(b, dx, v), -hamilton(a, dx, v)])

def norma(u, dx):
    """Norma diskret dx sum |u_j|^2."""
    return dx * np.sum(np.abs(u)**2)

L, N, t_akhir = 30.0, 150, 2.0
dx = L / N
x = np.arange(N) * dx
v = 0.5 * 0.04 * (x - L / 2)**2          # osilator lemah
u0 = np.pi**-0.25 * np.exp(-(x - 12)**2 / 2 + 1.5j * x)
acuan = solve_ivp(f, (0, t_akhir), u0, method="DOP853", args=(dx, v),
                  rtol=1e-13, atol=1e-14).y[:, -1]

print(f"y0 kompleks, N = {N}, rtol = 1e-6, atol = 1e-9")
print("metode  status  nfev   njev   galat     |dnorma|")
for metode in ("RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"):
    try:
        s = solve_ivp(f, (0, t_akhir), u0, method=metode, args=(dx, v),
                      rtol=1e-6, atol=1e-9)
    except ValueError as e:
        print(textwrap.fill(f"{metode:6s}  ditolak: {e}", 60,
                            subsequent_indent=" " * 8))
        continue
    u = s.y[:, -1]
    print(f"{metode:6s}  {s.status:4d}  {s.nfev:6d} {s.njev:5d}   "
          f"{np.abs(u - acuan).max():.1e}   "
          f"{abs(norma(u, dx) - norma(u0, dx)):.1e}")

y0 = np.concatenate([u0.real, u0.imag])
print("bentuk riil [Re u, Im u], 2N =", y0.size)
for metode in ("DOP853", "Radau", "LSODA"):
    s = solve_ivp(f_riil, (0, t_akhir), y0, method=metode, args=(dx, v),
                  rtol=1e-6, atol=1e-9)
    a, b = s.y[:, -1].reshape(2, -1)
    print(f"{metode:6s}  nfev {s.nfev:6d}   "
          f"galat {np.abs(a + 1j * b - acuan).max():.1e}")

fig, ax = plt.subplots(figsize=(4.843, 1.9))
ax.plot(x, np.abs(u0), "k", lw=0.6, label="$|u|$, $t=0$")
ax.plot(x, acuan.real, lw=0.6, label="$\\mathrm{Re}\\,u$, $t=2$")
ax.plot(x, acuan.imag, lw=0.6, label="$\\mathrm{Im}\\,u$, $t=2$")
ax.plot(x, np.abs(acuan), "C3", label="$|u|$, $t=2$")
ax.plot(x, v / 4, color="0.6", lw=0.6, ls=":", label="$v/4$")
ax.set(xlabel="$x$", ylim=(-0.8, 0.8))
ax.legend(ncol=2, loc="lower left")
fig.savefig("../gambar/bab12_metode.pdf")
