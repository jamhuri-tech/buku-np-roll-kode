import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def tengah(a):
    """Nilai di titik tengah: hasil[j] = (a_j + a_{j+1}) / 2."""
    return 0.5 * (a + np.roll(a, -1))

def div_flux(q, dx):
    """Beda flux (q_{j+1/2} - q_{j-1/2}) / dx; q[j] adalah q_{j+1/2}."""
    return (q - np.roll(q, 1)) / dx

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def koef_D(x):
    return 1 + 0.5 * np.cos(x)

def sumber(x, t):
    """s = u_t - (D u_x)_x untuk u = 1 + exp(-t) sin x."""
    return 0.5 * np.exp(-t) * np.sin(2 * x)

def eksak(x, t):
    return 1 + np.exp(-t) * np.sin(x)

def f_konservatif(t, u, x, dx, Dm):
    q = -Dm * (np.roll(u, -1) - u) / dx       # q_{j+1/2} = -D u_x
    return -div_flux(q, dx) + sumber(x, t)

def f_biasa(t, u, x, dx, D, Dx):
    return D * uxx(u, dx) + Dx * ux(u, dx) + sumber(x, t)

t_akhir = 2.0
opsi = dict(method="BDF", rtol=1e-10, atol=1e-12)
daftar_N = [16, 32, 64, 128, 256]
e1, e2 = [], []
for N in daftar_N:
    dx = 2 * np.pi / N
    x = np.arange(N) * dx
    Dm = koef_D(x + dx / 2)                    # D di x_{j+1/2}
    D, Dx = koef_D(x), -0.5 * np.sin(x)
    s1 = solve_ivp(f_konservatif, (0, t_akhir), eksak(x, 0),
                   args=(x, dx, Dm), **opsi)
    s2 = solve_ivp(f_biasa, (0, t_akhir), eksak(x, 0),
                   args=(x, dx, D, Dx), **opsi)
    e1.append(np.abs(s1.y[:, -1] - eksak(x, t_akhir)).max())
    e2.append(np.abs(s2.y[:, -1] - eksak(x, t_akhir)).max())

print("   N  konservatif  orde  bentuk biasa  orde")
for k, N in enumerate(daftar_N):
    p1 = f"{np.log2(e1[k - 1] / e1[k]):4.2f}" if k else "   -"
    p2 = f"{np.log2(e2[k - 1] / e2[k]):4.2f}" if k else "   -"
    print(f"{N:4d}   {e1[k]:.3e}   {p1}   {e2[k]:.3e}    {p2}")

# Massa dx*sum(u) tanpa sumber, kondisi awal tangga, N = 64
N = 64
dx = 2 * np.pi / N
x = np.arange(N) * dx
u0 = np.where(np.abs(x - np.pi) < 1, 1.0, 0.0)

def f_tanpa_sumber(t, u, dx, Dm):
    return -div_flux(-Dm * (np.roll(u, -1) - u) / dx, dx)

def f_biasa_tanpa_sumber(t, u, dx, D, Dx):
    return D * uxx(u, dx) + Dx * ux(u, dx)

m0 = dx * u0.sum()
a = solve_ivp(f_tanpa_sumber, (0, 1), u0, args=(dx, koef_D(x + dx / 2)),
              **opsi)
b = solve_ivp(f_biasa_tanpa_sumber, (0, 1), u0,
              args=(dx, koef_D(x), -0.5 * np.sin(x)), **opsi)
print(f"massa awal {m0:.12f}")
for nama, s in [("konservatif", a), ("bentuk biasa", b)]:
    dm = dx * s.y[:, -1].sum() - m0
    print(f"{nama:12s} t = 1: perubahan massa {dm:.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1, 1.15])
xh = np.linspace(0, 2 * np.pi, 400)
ax1.plot(xh, koef_D(xh), "k--", lw=0.8, label="$D(x)$")
for t in [0.0, 1.0, 2.0]:
    ax1.plot(xh, eksak(xh, t), label=f"$u(x,{t:g})$")
ax1.set(xlabel="$x$", xlim=(0, 2 * np.pi))
ax1.legend(loc="lower left")
h = 2 * np.pi / np.array(daftar_N)
ax2.loglog(h, e1, "o-", ms=3, label="konservatif")
ax2.loglog(h, e2, "s--", ms=3, label="bentuk biasa")
ax2.loglog(h, 0.5 * e1[0] * (h / h[0])**2, "k:", lw=0.7,
           label=r"$\propto\Delta x^2$")
ax2.set(xlabel=r"$\Delta x$", ylabel=r"galat maksimum pada $t=2$")
ax2.legend()
fig.savefig("../gambar/bab03_manufaktur.pdf")
