import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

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

def ux_upwind2(u, dx, c):
    """u_x upwind orde 2 (satu sisi) untuk suku c u_x, periodik."""
    kiri = (3 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / (2 * dx)
    kanan = (-3 * u + 4 * np.roll(u, -1) - np.roll(u, -2)) / (2 * dx)
    return np.where(c > 0, kiri, kanan)

def ux_upwind3(u, dx, c):
    """u_x upwind orde 3 (condong ke hulu) untuk suku c u_x."""
    kiri = (2 * np.roll(u, -1) + 3 * u - 6 * np.roll(u, 1)
            + np.roll(u, 2)) / (6 * dx)
    kanan = (-np.roll(u, -2) + 6 * np.roll(u, -1) - 3 * u
             - 2 * np.roll(u, 1)) / (6 * dx)
    return np.where(c > 0, kiri, kanan)

def f(t, u, dx, c, turunan):
    """Ruas kanan u_t = -c u_x; turunan(u, dx, c) dari daftar skema."""
    return -c * turunan(u, dx, c)

skema = {"sentral 2": lambda u, dx, c: ux(u, dx),
         "sentral 4": lambda u, dx, c: ux4(u, dx),
         "upwind 1": ux_upwind,
         "upwind 2": ux_upwind2,
         "upwind 3": ux_upwind3}

# Analisis Fourier: simbol sigma(theta) = dx * (operator e^{ij theta})
Nf = 256
j = np.arange(Nf)
theta = 2 * np.pi * np.arange(1, Nf // 2 + 1) / Nf
simbol = {nama: np.array([op(np.exp(1j * th * j), 1.0, 1.0)[0]
                          for th in theta])
          for nama, op in skema.items()}
print("k dx = pi/4 (8 titik per gelombang):")
for nama, sg in simbol.items():
    m = Nf // 8 - 1
    print(f"  {nama:9s}: c*/c = {sg[m].imag / theta[m]:.4f}, "
          f"laju redam dx/c = {sg[m].real:.4f}")

# Simulasi: profil Gauss dan profil tangga, dua putaran
L, c, t_akhir = 10.0, 1.0, 20.0
profil = {"Gauss": lambda x: np.exp(-2 * (x - 5.0)**2),
          "tangga": lambda x: np.where(np.abs(x - 5.0) < 1.5, 1.0, 0.0)}
opsi = dict(method="DOP853", rtol=1e-9, atol=1e-12)

def jalankan(nama, u0, N, t_eval=None):
    dx = L / N
    x = np.arange(N) * dx
    sol = solve_ivp(f, (0, t_akhir), u0(x), t_eval=t_eval,
                    args=(dx, c, skema[nama]), **opsi)
    return x, sol

print("galat maks Gauss di t = t_akhir (u0 periodik, kembali ke tempat):")
print("  skema      N=100     N=200     N=400   orde(200-400)")
hasil_g = {}
for nama in skema:
    g = []
    for N in (100, 200, 400):
        x, sol = jalankan(nama, profil["Gauss"], N)
        g.append(np.abs(sol.y[:, -1] - profil["Gauss"](x)).max())
        if N == 200:
            hasil_g[nama] = (x, sol)
    print(f"  {nama:9s} {g[0]:.2e}  {g[1]:.2e}  {g[2]:.2e}"
          f"   {np.log2(g[1] / g[2]):5.2f}")

print("tangga, N = 200, t = t_akhir:")
print("  skema      galat L1   min u    max u")
hasil = {}
for nama in skema:
    x, sol = jalankan(nama, profil["tangga"], 200,
                      t_eval=np.linspace(0, t_akhir, 201))
    u = sol.y[:, -1]
    e1 = (L / 200) * np.abs(u - profil["tangga"](x)).sum()
    hasil[nama] = (x, sol)
    print(f"  {nama:9s}  {e1:.4f}   {u.min():7.4f}  {u.max():7.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.843, 2.2))
for nama, sg in simbol.items():
    gaya = "--" if "upwind" in nama else "-"
    ax1.plot(theta, sg.imag / theta, gaya, label=nama)
    ax2.plot(theta, np.exp(-sg.real * 200), gaya, label=nama)
ax1.axhline(1, color="k", ls=":", lw=0.8)
ax1.set(xlabel=r"$k\Delta x$", ylabel=r"$c^*/c$", ylim=(0, 1.4))
ax2.set(xlabel=r"$k\Delta x$", ylabel="amplitudo, 1 putaran ($N=200$)")
ax1.legend(fontsize=7)
fig.savefig("../gambar/bab06_fourier.pdf")

tampil = ["sentral 2", "sentral 4", "upwind 1", "upwind 3"]
warna = {nama: f"C{i}" for i, nama in enumerate(skema)}
fig, axs = plt.subplots(2, 1, sharex=True, figsize=(4.843, 3.6))
for ax, (nm, u0), data in zip(axs, profil.items(), (hasil_g, hasil)):
    for nama in tampil:
        x, sol = data[nama]
        ax.plot(x, sol.y[:, -1], color=warna[nama], label=nama)
    ax.plot(x, u0(x), "k:", lw=0.8, label="eksak")
    ax.set(ylabel=f"$u$ ({nm})", xlim=(1.5, 8.5))
axs[1].set_xlabel("$x$")
axs[0].legend(fontsize=7, ncol=2, loc="upper left")
fig.savefig("../gambar/bab06_profil.pdf")

fig, axs = plt.subplots(2, 2, sharex=True, sharey=True,
                        figsize=(4.843, 3.6))
for ax, nama in zip(axs.flat, tampil):
    x, sol = hasil[nama]
    im = ax.pcolormesh(x, sol.t, sol.y.T, shading="auto",
                       rasterized=True, cmap="RdBu_r",
                       norm=TwoSlopeNorm(0, vmin=-0.4, vmax=1.4))
    ax.set_title(nama)
for ax in axs[1]:
    ax.set_xlabel("$x$")
for ax in axs[:, 0]:
    ax.set_ylabel("$t$")
fig.colorbar(im, ax=axs, shrink=0.8, label="$u$")
fig.savefig("../gambar/bab06_ruangwaktu.pdf")
