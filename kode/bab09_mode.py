import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def f_tetap(t, y, dx, c):
    """Tali ujung tetap u(0) = u(L) = 0; simpan x_1, ..., x_{N-1}."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0                   # g0
    up[-1] = 0.0                  # gL
    return np.concatenate([v, c**2 * (up - 2 * u + um) / dx**2])

def f_bebas(t, y, dx, c):
    """Tali ujung bebas u_x(0) = u_x(L) = 0; simpan x_0, ..., x_N."""
    u, v = y.reshape(2, -1)
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[1]                  # cermin, p0 = 0
    up[-1] = u[-2]                # cermin, pL = 0
    return np.concatenate([v, c**2 * (up - 2 * u + um) / dx**2])

def frekuensi(f, m, dx, c):
    """Frekuensi sudut mode normal: nilai eigen +i omega dari matriks f.

    Matriks kita bentuk dengan menerapkan f pada kolom identitas."""
    J = np.column_stack([f(0, e, dx, c) for e in np.eye(m)])
    omega = np.linalg.eigvals(J).imag
    return np.sort(omega)[-(m // 2):]      # pasangan +-omega: ambil separuh

L, c, N = 1.0, 1.0, 50
dx = L / N
w_tetap = frekuensi(f_tetap, 2 * (N - 1), dx, c)
w_bebas = frekuensi(f_bebas, 2 * (N + 1), dx, c)
print(" m   tetap/pi   bebas/pi   rumus diskret/pi   m c / L")
for m in (1, 2, 3, 5, 10, 25, 49):
    rumus = 2 * c / dx * np.sin(m * np.pi * dx / (2 * L))
    print(f"{m:2d}  {w_tetap[m - 1] / np.pi:9.5f}  "
          f"{w_bebas[m] / np.pi:9.5f}  {rumus / np.pi:13.5f}"
          f"       {m * c / L:5.1f}")
print("mode bebas m = 0 (tali bergeser utuh), omega = 0:",
      abs(w_bebas[0]) < 1e-5)

def petik(x, a, L):
    """Tali dipetik di x = a dengan simpangan 1 (segitiga)."""
    return np.where(x < a, x / a, (L - x) / (L - a))

def eksak(x, t, a, c, L):
    """d'Alembert dengan perluasan ganjil berperiode 2L."""
    def g(s):
        s = s % (2 * L)
        return np.where(s <= L, petik(s, a, L), -petik(2 * L - s, a, L))
    return 0.5 * (g(x - c * t) + g(x + c * t))

a, t_uji = 0.25, 0.37
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12)
print("   N   galat maks t = 0.37   orde")
galat_lama = None
for N in (100, 200, 400, 800):
    dx = L / N
    x = np.arange(1, N) * dx
    y0 = np.concatenate([petik(x, a, L), np.zeros(N - 1)])
    sol = solve_ivp(f_tetap, (0, t_uji), y0, args=(dx, c), **opsi)
    galat = np.abs(sol.y[:N - 1, -1] - eksak(x, t_uji, a, c, L)).max()
    orde = "  -" if galat_lama is None else \
        f"{np.log2(galat_lama / galat):5.2f}"
    print(f"{N:4d}      {galat:.3e}        {orde}")
    galat_lama = galat

# Gambar: bentuk tali dipetik (N = 200) dan frekuensi mode normal
N = 200
dx = L / N
x = np.arange(1, N) * dx
y0 = np.concatenate([petik(x, a, L), np.zeros(N - 1)])
t_gambar = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
sol = solve_ivp(f_tetap, (0, 1), y0, args=(dx, c), t_eval=t_gambar,
                **opsi)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
xb = np.linspace(0, L, 401)
for k, t in enumerate(t_gambar):
    axs[0].plot(x[::5], sol.y[:N - 1:5, k], "o", ms=1.2, color=f"C{k}")
    axs[0].plot(xb, eksak(xb, t, a, c, L), lw=0.6, color=f"C{k}",
                label=f"$t={t:g}$")
axs[0].set(xlabel="$x$", ylabel="$u$")
axs[0].legend(ncol=2, fontsize=6.5, loc="lower left")
m = np.arange(1, 50)
axs[1].plot(m, m * c / L, "k", lw=0.6, label="$m c/L$ (kontinu)")
axs[1].plot(m, w_tetap / np.pi, "o", ms=2, label="ujung tetap")
axs[1].plot(np.arange(1, 51), w_bebas[1:] / np.pi, "x", ms=2.5,
            label="ujung bebas")
axs[1].set(xlabel="mode $m$", ylabel=r"$\omega_m/\pi$")
axs[1].legend(loc="upper left")
fig.savefig("../gambar/bab09_mode.pdf")
