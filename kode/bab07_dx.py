import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def koreksi(u, g0, gL):
    """Putar lalu koreksi: Dirichlet pada grid sel."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 2 * g0 - u[0]
    up[-1] = 2 * gL - u[-1]
    return um, up

def f_kons(t, u, dx, Dm, Dp, g0, gL):
    """(D u_x)_x konservatif: flux di x_{j-1/2} dan x_{j+1/2}."""
    um, up = koreksi(u, g0, gL)
    q_kiri = -Dm * (u - um) / dx
    q_kanan = -Dp * (up - u) / dx
    return -(q_kanan - q_kiri) / dx

def f_luas(t, u, dx, Dj, dDj, g0, gL):
    """Bentuk diperluas D u_xx + D' u_x (tidak konservatif)."""
    um, up = koreksi(u, g0, gL)
    return (Dj * (up - 2 * u + um) / dx**2
            + dDj * (up - um) / (2 * dx))

def f_salah(t, u, dx, Dj, dDj, g0, gL):
    """SALAH: D u_xx tanpa suku D' u_x."""
    um, up = koreksi(u, g0, gL)
    return Dj * (up - 2 * u + um) / dx**2

L, D0, g0, gL, t_akhir = 1.0, 0.1, 1.0, 0.0, 40.0
b = 2.0                                       # D naik e^2 = 7.4 kali
D = lambda x: D0 * np.exp(b * x / L)
dD = lambda x: b / L * D(x)
u_tunak = lambda x: g0 + (gL - g0) * ((1 - np.exp(-b * x / L))
                                      / (1 - np.exp(-b)))

print("galat keadaan tunak:   konservatif  diperluas    salah")
hasil = {}
for N in (25, 50, 100, 200):
    dx = L / N
    x = (np.arange(N) + 0.5) * dx                # pusat sel
    opsi = dict(method="BDF", rtol=1e-10, atol=1e-13)
    argumen = {"konservatif": (f_kons, (dx, D(x - dx / 2),
                                        D(x + dx / 2), g0, gL)),
               "diperluas": (f_luas, (dx, D(x), dD(x), g0, gL)),
               "salah": (f_salah, (dx, D(x), dD(x), g0, gL))}
    baris = []
    for nama, (fn, arg) in argumen.items():
        s = solve_ivp(fn, (0, t_akhir), np.zeros(N), dense_output=True,
                      args=arg, **opsi)
        hasil[nama, N] = (x, s)
        baris.append(np.abs(s.y[:, -1] - u_tunak(x)).max())
    print(f"  N = {N:3d}:            " +
          "   ".join(f"{e:.3e}" for e in baris))

# Flux tunak: konstan di seluruh batang, eksak -D u' (konstan)
x, s = hasil["konservatif", 50]
dx = L / 50
um, up = koreksi(s.y[:, -1], g0, gL)
q = -D(x + dx / 2) * (up - s.y[:, -1]) / dx
print(f"flux tunak: min {q.min():.10f}, max {q.max():.10f}, "
      f"eksak {-D0 * b / L * (gL - g0) / (1 - np.exp(-b)):.10f}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.3, 1])
x, s = hasil["konservatif", 50]
for t in (0.05, 0.2, 0.5, 1.0):
    ax1.plot(x, s.sol(t), color="0.6", lw=0.7)
for nama, gaya in (("konservatif", "-"), ("salah", "--")):
    x, s = hasil[nama, 50]
    ax1.plot(x, s.y[:, -1], gaya, label=f"tunak, {nama}")
xh = np.linspace(0, L, 200)
ax1.plot(xh, u_tunak(xh), "k:", lw=0.8, label="tunak eksak")
ax1.set(xlabel="$x$", ylabel="$u$")
ax1.legend(fontsize=7)
for nama in ("konservatif", "diperluas", "salah"):
    Ns = [25, 50, 100, 200]
    e = [np.abs(hasil[nama, n][1].y[:, -1]
                - u_tunak(hasil[nama, n][0])).max() for n in Ns]
    ax2.loglog(Ns, e, "o-", ms=3, label=nama)
ax2.set_xticks(Ns, [f"{n}" for n in Ns])
ax2.minorticks_off()
ax2.set(xlabel="$N$", ylabel="galat tunak")
ax2.legend(fontsize=7)
fig.savefig("../gambar/bab07_dx.pdf")
