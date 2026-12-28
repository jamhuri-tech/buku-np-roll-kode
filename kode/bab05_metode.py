import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Panas periodik u_t = D u_xx pada 0 <= x < 1, 0 <= t <= t_akhir
L, D, t_akhir = 1.0, 0.01, 2.0

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D, hitung):
    """du/dt = D u_xx; hitung[0] mencatat semua panggilan f."""
    hitung[0] += 1
    return D * uxx(u, dx)

def eksak_pdb(x, t, dx, D):
    """Solusi eksak sistem PDB untuk dua mode sinus (mode 1 dan 5)."""
    u = 0.0
    for m, a in [(1, 1.0), (5, 0.5)]:
        lam = 4 * D / dx**2 * np.sin(np.pi * m * dx / L)**2
        u = u + a * np.sin(2 * np.pi * m * x / L) * np.exp(-lam * t)
    return u

metode = ["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]
hasil = {}
print("    N  metode  langkah   nfev  panggilan  njev  nlu   galat")
for N in [25, 50, 100, 200, 400]:
    dx = L / N
    x = np.arange(N) * dx
    for nama in metode:
        hitung = [0]
        s = solve_ivp(f, (0, t_akhir), eksak_pdb(x, 0, dx, D),
                      method=nama, rtol=1e-6, atol=1e-9,
                      args=(dx, D, hitung))
        galat = np.abs(s.y[:, -1] - eksak_pdb(x, t_akhir, dx, D)).max()
        hasil[nama, N] = (len(s.t) - 1, hitung[0], galat)
        print(f"{N:5d}  {nama:6s}  {len(s.t) - 1:6d}  {s.nfev:6d}  "
              f"{hitung[0]:8d}  {s.njev:4d}  {s.nlu:4d}  {galat:.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.843, 2.3))
NN = [25, 50, 100, 200, 400]
for nama, gaya in zip(metode, ["o-", "s-", "^-", "v--", "D--", "x:"]):
    ax1.loglog(NN, [hasil[nama, N][1] for N in NN], gaya, ms=3,
               label=nama)
    ax2.loglog(NN, [hasil[nama, N][2] for N in NN], gaya, ms=3)
ax1.loglog(NN, [4 * D * t_akhir * (N / L)**2 / 3.3 * 6 for N in NN],
           "k:", lw=0.6)
ax1.set(xlabel="$N$", ylabel="panggilan \\texttt{f} sebenarnya")
ax1.legend(fontsize=7, ncol=2)
ax2.set(xlabel="$N$", ylabel=r"galat pada $t=t_{\mathrm{akhir}}$")
fig.savefig("../gambar/bab05_metode.pdf")
