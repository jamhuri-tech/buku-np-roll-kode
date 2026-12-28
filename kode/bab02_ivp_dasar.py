import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Grid periodik dan satu mode sinus sebagai kondisi awal
L, N, D = 1.0, 50, 0.05
dx = L / N
x = np.arange(N) * dx
u0 = np.sin(2 * np.pi * x)

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, u, dx, D):
    """Ruas kanan sistem PDB: du/dt = D u_xx."""
    return D * uxx(u, dx)

def semi_eksak(x, t, dx, D):
    """Solusi eksak sistem PDB: mode sinus meluruh dengan laju D*lam."""
    lam = 4 / dx**2 * np.sin(np.pi * dx)**2
    return np.exp(-D * lam * t) * np.sin(2 * np.pi * x)

sol = solve_ivp(f, (0, 1), u0, method="BDF", t_eval=[0, 0.5, 1],
                args=(dx, D), rtol=1e-6, atol=1e-9)
print("sol.t       :", sol.t)
print("sol.y.shape :", sol.y.shape)
print("status      :", sol.status, " success:", sol.success)
print("nfev, njev, nlu :", sol.nfev, sol.njev, sol.nlu)

metode = ["RK45", "DOP853", "Radau", "BDF"]
rtols = 10.0**-np.arange(3, 11)
galat = np.zeros((len(metode), len(rtols)))
nfev = np.zeros((len(metode), len(rtols)), dtype=int)
for i, m in enumerate(metode):
    for k, rt in enumerate(rtols):
        s = solve_ivp(f, (0, 1), u0, method=m, args=(dx, D),
                      rtol=rt, atol=1e-12)
        galat[i, k] = np.max(np.abs(s.y[:, -1]
                                    - semi_eksak(x, 1, dx, D)))
        nfev[i, k] = s.nfev

print("rtol   " + "".join(f"{m:>9s}" for m in metode) + "  (galat)")
for k in [0, 3, 6]:
    isi = "".join(f"{g:9.1e}" for g in galat[:, k])
    print(f"{rtols[k]:5.0e}  " + isi)
print("rtol   " + "".join(f"{m:>9s}" for m in metode) + "  (nfev)")
for k in [0, 3, 6]:
    isi = "".join(f"{n:9d}" for n in nfev[:, k])
    print(f"{rtols[k]:5.0e}  " + isi)

fig, (ax1, ax2) = plt.subplots(1, 2)
for i, m in enumerate(metode):
    gaya = "o-" if m in ("Radau", "BDF") else "s--"
    ax1.loglog(rtols, galat[i], gaya, ms=2.5, label=m)
    ax2.loglog(rtols, nfev[i], gaya, ms=2.5)
amp = np.max(np.abs(semi_eksak(x, 1, dx, D)))
ax1.loglog(rtols, rtols * amp, "k:", lw=0.8, label="rtol$\\cdot|u|$")
ax1.set(xlabel="rtol", ylabel="galat pada $t=1$")
ax2.set(xlabel="rtol", ylabel="nfev")
ax1.invert_xaxis()
ax2.invert_xaxis()
ax1.legend(fontsize=6.5)
fig.savefig("../gambar/bab02_ivp_dasar.pdf")
