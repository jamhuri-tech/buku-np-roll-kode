import numpy as np
from scipy.integrate import RK23, RK45, DOP853
import matplotlib.pyplot as plt

# Grid periodik x_j = j*dx, j = 0, ..., N-1, dan Dirichlet x_1..x_{N-1}
L, N, D, c = 1.0, 32, 0.01, 1.0
dx = L / N

def matriks_roll(N, s):
    """Matriks M dengan M @ u == np.roll(u, s), untuk u berukuran N."""
    return np.roll(np.eye(N), s, axis=0)

Sp, Sm = matriks_roll(N, -1), matriks_roll(N, 1)    # S dan S^T
I = np.eye(N)
A_dif = D * (Sp - 2 * I + Sm) / dx**2               # D u_xx periodik
A_sen = -c * (Sp - Sm) / (2 * dx)                   # -c u_x sentral
A_up = -c * (I - Sm) / dx                           # -c u_x upwind
A_dir = A_dif[:-1, :-1]          # Dirichlet: N-1 titik, tanpa pojok

print("cek matriks_roll:",
      np.allclose(Sp @ np.arange(N), np.roll(np.arange(N), -1)))

theta = 2 * np.pi * np.arange(N) / N
rumus = {"difusi": -4 * D / dx**2 * np.sin(theta / 2)**2,
         "sentral": -1j * c / dx * np.sin(theta),
         "upwind": -c / dx * (1 - np.exp(-1j * theta))}
m = np.arange(1, N)
rumus["Dirichlet"] = -4 * D / dx**2 * np.sin(m * np.pi / (2 * N))**2
lam = {"difusi": np.linalg.eigvals(A_dif),
       "sentral": np.linalg.eigvals(A_sen),
       "upwind": np.linalg.eigvals(A_up),
       "Dirichlet": np.linalg.eigvals(A_dir)}

print("operator    maks |lambda|  rumus       selisih himpunan")
for nama in lam:
    a, b = lam[nama], rumus[nama]
    beda = max(np.abs(a[:, None] - b[None, :]).min(axis=1))
    print(f"{nama:10s}  {np.abs(a).max():10.4f}  "
          f"{np.abs(b).max():10.4f}  {beda:.1e}")

def r(z, A, b):
    """Fungsi stabilitas metode Runge-Kutta eksplisit (A, b)."""
    g = []
    for i in range(len(b)):
        g.append(1 + z * sum(A[i, j] * g[j] for j in range(i)))
    return 1 + z * sum(b[i] * g[i] for i in range(len(b)))

def batas_sumbu(A, b, arah):
    """Titik terjauh sepanjang arah (-1 atau 1j) dengan |r| <= 1."""
    jarak = np.linspace(1e-6, 8, 80001)
    rusak = np.abs(r(arah * jarak, A, b)) > 1 + 1e-12
    return jarak[np.argmax(rusak)] if rusak.any() else np.inf

metode = {"RK23": RK23, "RK45": RK45, "DOP853": DOP853}
print("metode   batas real  batas imajiner")
batas = {}
for nama, kelas in metode.items():
    s = kelas.n_stages
    A, b = kelas.A[:s, :s], kelas.B
    batas[nama] = (batas_sumbu(A, b, -1), batas_sumbu(A, b, 1j))
    print(f"{nama:7s}  {batas[nama][0]:9.3f}  {batas[nama][1]:9.3f}")

print(f"Euler, difusi: dt_maks = dx^2/(2D) = {dx**2 / (2 * D):.4e}")
print(f"Euler, upwind: dt_maks = dx/|c|    = {dx / abs(c):.4e}")
lmax = 4 * D / dx**2
print(f"difusi: lambda_maks = {lmax:.2f}")
for nama, (br, bi) in batas.items():
    print(f"  {nama:7s} dt_maks = {br / lmax:.4e}"
          f"  (= {br / 4:.3f} dx^2/D)")

# Gambar 1: spektrum ketiga operator periodik (dikali dx)
fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.75))
judul = {"difusi": r"$D\,u_{xx}$ (kali $\Delta x^2/D$)",
         "sentral": r"$-c\,u_x$ sentral (kali $\Delta x/c$)",
         "upwind": r"$-c\,u_x$ \emph{upwind} (kali $\Delta x/c$)"}
skala = {"difusi": dx**2 / D, "sentral": dx / c, "upwind": dx / c}
for ax, nama in zip(axs, judul):
    z = lam[nama] * skala[nama]
    ax.plot(z.real, z.imag, "o", ms=2.5)
    ax.axhline(0, color="0.7", lw=0.5)
    ax.axvline(0, color="0.7", lw=0.5)
    ax.set(title=judul[nama], xlabel=r"$\mathrm{Re}$",
           xlim=(-4.5, 0.5), ylim=(-2.2, 2.2))
axs[0].set_ylabel(r"$\mathrm{Im}$")
fig.savefig("../gambar/bab05_spektrum.pdf")

# Gambar 2: daerah stabilitas |r(z)| <= 1 dan batas BDF orde 1..5
xr, yi = np.linspace(-7, 3, 501), np.linspace(-7, 7, 701)
zg = xr[None, :] + 1j * yi[:, None]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.843, 2.8))
for (nama, kelas), w in zip(metode.items(), ["C0", "C1", "C2"]):
    s = kelas.n_stages
    ax1.contour(xr, yi, np.abs(r(zg, kelas.A[:s, :s], kelas.B)),
                levels=[1], colors=w, linewidths=1.0)
    ax1.plot([], [], color=w, label=nama)
dt = 0.9 * batas["RK45"][0] / lmax
ax1.plot((dt * lam["difusi"]).real, 0 * lam["difusi"].real, "k.",
         ms=2)
ax1.set(xlabel=r"$\mathrm{Re}\,z$", ylabel=r"$\mathrm{Im}\,z$",
        aspect="equal", title="eksplisit (stabil di dalam)")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
           fontsize=7, handlelength=1.2, columnspacing=0.8)
th = np.linspace(0, 2 * np.pi, 400)
w = 1 - np.exp(-1j * th)
for k in range(1, 6):
    zb = sum(w**j / j for j in range(1, k + 1))
    ax2.plot(zb.real, zb.imag, label=f"BDF{k}")
ax2.set(xlabel=r"$\mathrm{Re}\,z$", xlim=(-7, 15), ylim=(-11, 11),
        aspect="equal", title="BDF (stabil di luar)")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
           fontsize=7, handlelength=1.2, columnspacing=0.8)
fig.savefig("../gambar/bab05_stabilitas.pdf")
