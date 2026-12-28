import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

def f_upwind3(t, u, dx, c, g):
    """u_t + c u_x = 0 (c > 0), masuk u(0, t) = g(t), keluar bebas."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    umm = np.roll(u, 2)
    um[0] = g(t)                                  # u_0: data masuk
    umm[1] = g(t)                                 # u_0 untuk j = 2
    umm[0] = 3 * g(t) - 3 * u[0] + u[1]           # u_{-1}: ekstrapolasi
    up[-1] = 3 * u[-1] - 3 * u[-2] + u[-3]        # u_{N+1}: ekstrapolasi
    return -c * (2 * up + 3 * u - 6 * um + umm) / (6 * dx)

def f_upwind1(t, u, dx, c, g):
    """Upwind orde 1: hanya batas masuk yang perlu dikoreksi."""
    um = np.roll(u, 1)
    um[0] = g(t)
    return -c * (u - um) / dx

def f_sentral(t, u, dx, c, g, keluar):
    """Central difference; keluar(u) memberi nilai u_{N+1}."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = g(t)
    up[-1] = keluar(u)
    return -c * (up - um) / (2 * dx)

L, c, t_akhir = 10.0, 1.0, 10.0
u0 = lambda x: np.exp(-2 * (x - 3.0)**2)
g = lambda t: 0.6 * np.exp(-4 * (t - 3.0)**2)

def eksak(x, t):
    """Karakteristik: dari u0 jika x > ct, dari batas jika x < ct."""
    return np.where(x > c * t, u0(x - c * t), g(t - x / c))

varian = {
    "upwind 3": (f_upwind3, ()),
    "upwind 1": (f_upwind1, ()),
    "sentral, ekstrapolasi": (f_sentral, (lambda u: 2 * u[-1] - u[-2],)),
    "sentral, u_{N+1} = 0": (f_sentral, (lambda u: 0.0,)),
}
opsi = dict(method="DOP853", rtol=1e-9, atol=1e-12)

def jalankan(nama, N, t_eval=None):
    dx = L / N
    x = np.arange(1, N + 1) * dx                  # x_1, ..., x_N
    fungsi, ekstra = varian[nama]
    sol = solve_ivp(fungsi, (0, t_akhir), u0(x), t_eval=t_eval,
                    args=(dx, c, g) + ekstra, **opsi)
    return x, sol

print("galat maks di t = t_akhir:")
print("  varian                  N=100     N=200     N=400   orde")
for nama in varian:
    e = []
    for N in (100, 200, 400):
        x, sol = jalankan(nama, N)
        e.append(np.abs(sol.y[:, -1] - eksak(x, t_akhir)).max())
    print(f"  {nama:22s} {e[0]:.2e}  {e[1]:.2e}  {e[2]:.2e}"
          f"  {np.log2(e[1] / e[2]):5.2f}")

# Kestabilan: nilai eigen matriks sistem (g = 0), kolom demi kolom
N = 100
nol = lambda t: 0.0
print("max Re(lambda) * dx / c, N = 100:")
for nama, (fungsi, ekstra) in varian.items():
    I = np.eye(N)
    A = np.column_stack([fungsi(0, I[:, k], L / N, c, nol, *ekstra)
                         for k in range(N)])
    lam = np.linalg.eigvals(A)
    print(f"  {nama:22s} {lam.real.max() * (L / N) / c:+.2e}")

N = 200
tt = np.linspace(0, t_akhir, 201)
hasil = {nama: jalankan(nama, N, t_eval=tt) for nama in varian}
fig, axs = plt.subplots(1, 2, sharey=True, figsize=(4.843, 2.3))
for ax, nama in zip(axs, ["upwind 3", "sentral, u_{N+1} = 0"]):
    x, sol = hasil[nama]
    im = ax.pcolormesh(x, tt, sol.y.T, shading="auto", rasterized=True,
                       cmap="RdBu_r", norm=TwoSlopeNorm(0, -1, 1))
    ax.plot(c * tt, tt, "k--", lw=0.6)          # karakteristik x = ct
    ax.set(xlabel="$x$", xlim=(0, L), title=nama.replace(
        "u_{N+1}", "$u_{N+1}$"))
axs[0].set_ylabel("$t$")
fig.colorbar(im, ax=axs, label="$u$")
fig.savefig("../gambar/bab06_masuk_keluar.pdf")

fig, ax = plt.subplots(figsize=(4.843, 2.0))
for nama, (x, sol) in hasil.items():
    ax.plot(x, sol.y[:, -1], label=nama.replace("u_{N+1}", "$u_{N+1}$"))
ax.plot(x, eksak(x, t_akhir), "k:", lw=0.8, label="eksak")
ax.set(xlabel="$x$", ylabel=f"$u(x,{t_akhir:g})$", ylim=(-1.2, 1.3))
ax.legend(fontsize=7, ncol=2, loc="lower left")
fig.savefig("../gambar/bab06_keluar_profil.pdf")
