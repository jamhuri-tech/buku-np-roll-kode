import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Solusi manufaktur pada 0 <= x <= 1 dengan D = 1:
# u = x + exp(-t) cos(3x + 1), sumber s = u_t - u_xx.

def eksak(x, t):
    return x + np.exp(-t) * np.cos(3 * x + 1)

def eksak_x(x, t):
    return 1 - 3 * np.exp(-t) * np.sin(3 * x + 1)

def sumber(x, t):
    return 8 * np.exp(-t) * np.cos(3 * x + 1)

# Data batas yang cocok dengan solusi manufaktur
def g0(t): return eksak(0.0, t)
def gL(t): return eksak(1.0, t)
def p0(t): return eksak_x(0.0, t)
def pL(t): return eksak_x(1.0, t)
def ui0(t, b): return eksak(0.0, t) - eksak_x(0.0, t) / b
def uiL(t, b): return eksak(1.0, t) + eksak_x(1.0, t) / b

def f(t, u, x, dx, b, kiri, kanan):
    """u_t = u_xx + s; kiri/kanan mengisi um[0] dan up[-1]."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = kiri(t, u, dx, b)
    up[-1] = kanan(t, u, dx, b)
    return (up - 2 * u + um) / dx**2 + sumber(x, t)

# Isi um[0] dan up[-1] untuk setiap jenis batas (Tabel koreksi)
def rob_sel(ub, ui, dx, b):
    """Ghost cell-centered untuk Robin dengan koefisien b."""
    return ((2 - b * dx) * ub + 2 * b * dx * ui) / (2 + b * dx)

koreksi = {
    "D titik": (lambda t, u, dx, b: g0(t),
                lambda t, u, dx, b: gL(t)),
    "N titik": (lambda t, u, dx, b: u[1] - 2 * dx * p0(t),
                lambda t, u, dx, b: u[-2] + 2 * dx * pL(t)),
    "R titik": (
        lambda t, u, dx, b: u[1] - 2 * dx * b * (u[0] - ui0(t, b)),
        lambda t, u, dx, b: u[-2] - 2 * dx * b * (u[-1] - uiL(t, b))),
    "D-N titik": (lambda t, u, dx, b: g0(t),
                  lambda t, u, dx, b: u[-2] + 2 * dx * pL(t)),
    "D sel": (lambda t, u, dx, b: 2 * g0(t) - u[0],
              lambda t, u, dx, b: 2 * gL(t) - u[-1]),
    "N sel": (lambda t, u, dx, b: u[0] - dx * p0(t),
              lambda t, u, dx, b: u[-1] + dx * pL(t)),
    "R sel": (lambda t, u, dx, b: rob_sel(u[0], ui0(t, b), dx, b),
              lambda t, u, dx, b: rob_sel(u[-1], uiL(t, b), dx, b)),
    "N salah": (lambda t, u, dx, b: u[0] - dx * p0(t),
                lambda t, u, dx, b: u[-1] + dx * pL(t)),
}

def grid(nama, N, L):
    """Titik yang disimpan untuk setiap jenis grid dan batas."""
    dx = L / N
    if nama == "D titik":
        return np.arange(1, N) * dx, dx          # x_1..x_{N-1}
    if nama == "D-N titik":
        return np.arange(1, N + 1) * dx, dx      # x_1..x_N
    if nama.endswith("sel"):
        return (np.arange(N) + 0.5) * dx, dx     # pusat sel
    return np.arange(N + 1) * dx, dx             # x_0..x_N

L, t_akhir, beta = 1.0, 1.0, 2.0
daftar_N = [10, 20, 40, 80, 160]
opsi = dict(method="BDF", rtol=1e-10, atol=1e-12)
galat = {}
for nama, (kiri, kanan) in koreksi.items():
    galat[nama] = []
    for N in daftar_N:
        x, dx = grid(nama, N, L)
        s = solve_ivp(f, (0, t_akhir), eksak(x, 0),
                      args=(x, dx, beta, kiri, kanan), **opsi)
        galat[nama].append(np.abs(s.y[:, -1] - eksak(x, t_akhir)).max())

print("galat maksimum pada t = 1 (orde teramati di baris bawah)")
print("N         " + "".join(f"{N:>10d}" for N in daftar_N))
for nama, e in galat.items():
    e = np.array(e)
    p = np.log2(e[:-1] / e[1:])
    print(f"{nama:10s}" + "".join(f"{v:10.2e}" for v in e))
    print(" " * 20 + "".join(f"{v:10.2f}" for v in p))

fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
h = L / np.array(daftar_N)
gaya = ["o-", "s-", "^-", "v-"]
for k, nama in enumerate(["D titik", "N titik", "R titik", "D-N titik"]):
    ax1.loglog(h, galat[nama], gaya[k], ms=3, label=nama)
for k, nama in enumerate(["D sel", "N sel", "R sel", "N salah"]):
    ax2.loglog(h, galat[nama], gaya[k], ms=3, label=nama)
for ax in (ax1, ax2):
    ax.loglog(h, 0.3 * h**2, "k:", lw=0.7, label=r"$\propto\Delta x^2$")
    ax.set(xlabel=r"$\Delta x$")
    ax.legend(fontsize=7)
ax1.set(ylabel=r"galat maksimum pada $t=1$", title="vertex-centered")
ax2.set(title="cell-centered (dan satu yang salah)")
fig.savefig("../gambar/bab04_orde.pdf")
