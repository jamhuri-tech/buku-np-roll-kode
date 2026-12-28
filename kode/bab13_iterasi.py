import numpy as np
import matplotlib.pyplot as plt

def putar(u, g0, gL):
    """Tetangga kiri dan kanan dengan koreksi Dirichlet."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = g0
    up[-1] = gL
    return um, up

def residu(u, s, dx, g0, gL):
    """r = s + u_xx, nol tepat di solusi sistem diskret."""
    um, up = putar(u, g0, gL)
    return s + (um - 2 * u + up) / dx**2

def jacobi(u, s, dx, g0, gL, merah, omega):
    """Satu sapuan Jacobi: semua titik memakai nilai lama."""
    um, up = putar(u, g0, gL)
    return (um + up + dx**2 * s) / 2

def sor(u, s, dx, g0, gL, merah, omega):
    """Satu sapuan SOR merah-hitam; omega = 1 adalah Gauss-Seidel."""
    for masker in (merah, ~merah):
        um, up = putar(u, g0, gL)
        baru = (1 - omega) * u + omega * (um + up + dx**2 * s) / 2
        u = np.where(masker, baru, u)
    return u

def iterasi(sapu, s, dx, g0, gL, omega=1.0, tol=1e-8, maks=10**6):
    """Ulangi sapuan sampai |r| / |r0| < tol; kembalikan u dan riwayat."""
    u = np.zeros_like(s)
    merah = np.arange(1, s.size + 1) % 2 == 0     # j genap
    r0 = np.abs(residu(u, s, dx, g0, gL)).max()
    riwayat = [1.0]
    while riwayat[-1] > tol and len(riwayat) <= maks:
        u = sapu(u, s, dx, g0, gL, merah, omega)
        riwayat.append(np.abs(residu(u, s, dx, g0, gL)).max() / r0)
    return u, np.array(riwayat)

def eksak(x):
    """Solusi -u'' = pi^2 sin(pi x) dengan u(0) = 0, u(1) = 1."""
    return np.sin(np.pi * x) + x

L, g0, gL = 1.0, 0.0, 1.0
print("    N  metode   iterasi  ramalan    rho_ukur   rho_teori   galat")
hasil = {}
for N in (32, 64, 128):
    dx = L / N
    x = np.arange(1, N) * dx
    s = np.pi**2 * np.sin(np.pi * x)
    rho_j = np.cos(np.pi * dx)
    w_opt = 2 / (1 + np.sin(np.pi * dx))
    kasus = [("Jacobi", jacobi, 1.0, rho_j),
             ("GS", sor, 1.0, rho_j**2),
             ("SOR", sor, w_opt, w_opt - 1)]
    for nama, sapu, omega, rho in kasus:
        u, rw = iterasi(sapu, s, dx, g0, gL, omega)
        k = len(rw) - 1
        m = max(k // 4, 1)
        ukur = (rw[-1] / rw[-1 - m])**(1 / m)
        ramal = np.log(1e-8) / np.log(rho)
        galat = np.abs(u - eksak(x)).max()
        print(f"  {N:3d}  {nama:6s}  {k:7d}  {ramal:8.0f}   {ukur:.6f}"
              f"   {rho:.6f}   {galat:.2e}")
        hasil[N, nama] = rw

N = 64
dx = L / N
x = np.arange(1, N) * dx
s = np.pi**2 * np.sin(np.pi * x)
omegas = np.linspace(1.0, 1.98, 50)
banyak = [len(iterasi(sor, s, dx, g0, gL, w)[1]) - 1 for w in omegas]
w_opt = 2 / (1 + np.sin(np.pi * dx))
print(f"N = 64: omega_opt teori {w_opt:.4f}, terbaik dari pindaian "
      f"{omegas[np.argmin(banyak)]:.4f} ({min(banyak)} iterasi)")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
for nama in ("Jacobi", "GS", "SOR"):
    rw = hasil[64, nama]
    axs[0].loglog(np.arange(1, rw.size), rw[1:], label=nama)
axs[0].set(xlabel="iterasi $k$", ylim=(1e-9, 2),
           ylabel=r"$\|\mathbf{r}^{(k)}\|/\|\mathbf{r}^{(0)}\|$")
axs[0].legend()
axs[1].plot(omegas, banyak, "o-", ms=2)
axs[1].axvline(w_opt, color="k", ls="--", lw=0.6)
axs[1].set(xlabel=r"$\omega$", ylabel="iterasi", yscale="log")
fig.savefig("../gambar/bab13_iterasi.pdf")
