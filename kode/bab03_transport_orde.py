import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def ux4(u, dx):
    """Turunan pertama central difference orde 4, periodik."""
    return (-np.roll(u, -2) + 8 * np.roll(u, -1)
            - 8 * np.roll(u, 1) + np.roll(u, 2)) / (12 * dx)

def ux_maju(u, dx):
    """Turunan pertama beda maju orde 1, periodik."""
    return (np.roll(u, -1) - u) / dx

def ux_mundur(u, dx):
    """Turunan pertama beda mundur orde 1, periodik."""
    return (u - np.roll(u, 1)) / dx

def ux_upwind(u, dx, c):
    """u_x upwind untuk suku c u_x (c skalar atau array)."""
    return np.where(c > 0, ux_mundur(u, dx), ux_maju(u, dx))

def f(t, u, dx, c, turunan):
    """Ruas kanan u_t = -c u_x; turunan adalah fungsi dari kamus."""
    return -c * turunan(u, dx)

def f_upwind(t, u, dx, c):
    return -c * ux_upwind(u, dx, c)

L, c, t_akhir = 10.0, 1.0, 50.0               # lima putaran

def eksak(x, t):
    """Gauss periodik yang bergeser dengan kecepatan c."""
    xi = (x - c * t) % L
    return np.exp(-2 * (xi - 5.0)**2)

opsi = dict(method="DOP853", rtol=1e-9, atol=1e-12)
skema = {"orde 2": (f, ux), "orde 4": (f, ux4), "upwind": (f_upwind,)}
daftar_N = [50, 100, 200, 400]
galat = {nama: [] for nama in skema}
profil = {}                                    # hasil N = 100
for N in daftar_N:
    dx = L / N
    x = np.arange(N) * dx
    for nama, (fungsi, *turunan) in skema.items():
        sol = solve_ivp(fungsi, (0, t_akhir), eksak(x, 0),
                        t_eval=[t_akhir], args=(dx, c, *turunan), **opsi)
        galat[nama].append(np.abs(sol.y[:, -1] - eksak(x, t_akhir)).max())
        if N == 100:
            profil[nama] = (x, sol.y[:, -1], sol.nfev)

print("   N   orde 2     orde 4     upwind")
for k, N in enumerate(daftar_N):
    print(f"{N:4d}  " + "  ".join(f"{galat[n][k]:.2e}" for n in skema))
for nama in skema:
    e = galat[nama]
    print(f"{nama:7s}: orde teramati {np.log2(e[-2] / e[-1]):.2f}, "
          f"nfev (N = 100) {profil[nama][2]}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.5, 1])
xh = np.linspace(0, L, 801)
ax1.plot(xh, eksak(xh, t_akhir), "k--", lw=0.8, label="eksak")
for nama, (x, u, _) in profil.items():
    ax1.plot(x, u, label=nama)
ax1.set(xlabel="$x$", ylabel=f"$u(x,{t_akhir:g})$", xlim=(2.5, 7.5))
ax1.legend(loc="upper left")
h = L / np.array(daftar_N)
for nama, gaya in zip(skema, ["o-", "s-", "v-"]):
    ax2.loglog(h, galat[nama], gaya, ms=3, label=nama)
ax2.set(xlabel=r"$\Delta x$", ylabel=f"galat maksimum, $t={t_akhir:g}$")
ax2.set_xticks(h, [f"{v:g}" for v in h], minor=False)
ax2.minorticks_off()
ax2.legend(loc="lower right")
fig.savefig("../gambar/bab03_transport_orde.pdf")
