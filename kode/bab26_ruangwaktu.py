import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def grad_lap(u, h):
    """u_x, u_y, dan Laplacian 5 titik, periodik."""
    xm, xp = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    ym, yp = np.roll(u, 1, axis=1), np.roll(u, -1, axis=1)
    return ((xp - xm) / (2 * h), (yp - ym) / (2 * h),
            (xm + xp + ym + yp - 4 * u) / h**2)

def ruas(u, h, D, v):
    """D lap u - v . grad u - u^3."""
    ux, uy, lap = grad_lap(u, h)
    return D * lap - v[0] * ux - v[1] * uy - u**3

def eksak(t, X, Y):
    """Solusi pilihan u, turunan waktunya, dan sumber s."""
    a, b = X + 2 * t, 2 * Y - 3 * t
    u = np.sin(a) * np.cos(b)
    ut = 2 * np.cos(a) * np.cos(b) + 3 * np.sin(a) * np.sin(b)
    ux, uy = np.cos(a) * np.cos(b), -2 * np.sin(a) * np.sin(b)
    return u, ut, ut - (-5 * D * u - v[0] * ux - v[1] * uy - u**3)

def f(t, y, X, Y, h, D, v, diskret):
    """Sumber s dari PDP, atau sumber yang meniadakan galat ruang."""
    u = y.reshape(X.shape)
    um, ut, s = eksak(t, X, Y)
    if diskret:
        s = ut - ruas(um, h, D, v)
    return (ruas(u, h, D, v) + s).ravel()

def rk3(f, u, t_akhir, n, args):
    """n langkah Runge--Kutta orde 3 (Kutta) dengan langkah tetap."""
    dt = t_akhir / n
    for i in range(n):
        t = i * dt
        k1 = f(t, u, *args)
        k2 = f(t + dt / 2, u + dt / 2 * k1, *args)
        k3 = f(t + dt, u + dt * (2 * k2 - k1), *args)
        u = u + dt / 6 * (k1 + 4 * k2 + k3)
    return u

def siapkan(N, diskret=False):
    """Kondisi awal, solusi pada t_akhir, dan argumen f."""
    x = 2 * np.pi * np.arange(N) / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    return (eksak(0, X, Y)[0].ravel(), eksak(t_akhir, X, Y)[0].ravel(),
            (X, Y, 2 * np.pi / N, D, v, diskret))

def tulis(nama, n, galat):
    """Cetak satu baris galat dan ordenya."""
    orde = np.log2(np.array(galat[:-1]) / np.array(galat[1:]))
    print(f"{nama:20s}" + " ".join(f"{e:.2e}" for e in galat)
          + "  orde " + " ".join(f"{p + 0.0:.2f}" for p in orde))

D, v, t_akhir = 0.02, (1.0, 0.5), 1.0

# 1) Orde waktu di grid tetap N = 32, dibandingkan dengan tiga acuan
N, langkah = 32, (20, 40, 80, 160)
u0, ue, args = siapkan(N)
acuan = solve_ivp(f, (0, t_akhir), u0, method="DOP853", rtol=1e-12,
                  atol=1e-13, args=args).y[:, -1]
u = [rk3(f, u0, t_akhir, n, args) for n in langkah]
args_h = siapkan(N, diskret=True)[2]
uh = [rk3(f, u0, t_akhir, n, args_h) for n in langkah]
print("RK3, N = 32; banyaknya langkah", *langkah)
pde = [np.abs(w - ue).max() for w in u]
pdb = [np.abs(w - acuan).max() for w in u]
dis = [np.abs(w - ue).max() for w in uh]
tulis("terhadap solusi PDP", langkah, pde)
tulis("terhadap solusi PDB", langkah, pdb)
tulis("sumber diskret", langkah, dis)

# 2) Orde ruang pada langkah waktu yang sangat kecil
ukuran = (16, 32, 64, 128)
ruang = []
for N in ukuran:
    u0, ue, args = siapkan(N)
    ruang.append(np.abs(rk3(f, u0, t_akhir, 250, args) - ue).max())
print("RK3 250 langkah; N", *ukuran)
tulis("galat ruang", ukuran, ruang)

# 3) Keduanya sekaligus: dt sebanding dengan h
sama = []
for N in ukuran:
    u0, ue, args = siapkan(N)
    sama.append(np.abs(rk3(f, u0, t_akhir, 5 * N // 4, args) - ue).max())
tulis("langkah 1.25 N", ukuran, sama)

# 4) solve_ivp: toleransi mana yang cukup?
print("RK45: rtol, galat pada N", *ukuran)
rtol = 10.0**-np.arange(2, 7)
peta = np.empty((rtol.size, len(ukuran)))
for i, tol in enumerate(rtol):
    for j, N in enumerate(ukuran):
        u0, ue, args = siapkan(N)
        sol = solve_ivp(f, (0, t_akhir), u0, t_eval=[t_akhir],
                        rtol=tol, atol=tol / 100, args=args)
        peta[i, j] = np.abs(sol.y[:, -1] - ue).max()
    tulis(f"  {tol:.0e}", ukuran, peta[i])

# 5) Gambar
fig, ax = plt.subplots(1, 2, figsize=(4.843, 2.3), sharey=True)
dt = t_akhir / np.array(langkah)
ax[0].loglog(dt, pde, "o-", ms=3, label="terhadap PDP")
ax[0].loglog(dt, pdb, "s-", ms=3, label="terhadap PDB")
ax[0].loglog(dt, dis, "x--", ms=4, label="sumber diskret")
ax[0].axhline(ruang[1], color="0.5", lw=0.7, ls=":")
ax[0].set(xlabel=r"$\Delta t$", ylabel="galat maksimum",
          title="RK3, $N=32$", xticks=dt,
          xticklabels=[f"1/{n}" for n in langkah])
ax[0].minorticks_off()
ax[0].legend(loc="center left", bbox_to_anchor=(0, 0.6))
warna = plt.cm.viridis(np.linspace(0, 0.85, 4))
for i, c in zip((0, 1, 2, 4), warna):
    ax[1].loglog(ukuran, peta[i], "o-", ms=3, color=c,
                 label=rf"$10^{{{int(np.log10(rtol[i]))}}}$")
ax[1].loglog(ukuran, 30 / np.array(ukuran)**2.0, "k:", lw=0.8)
ax[1].set(xlabel="$N$", title=r"\texttt{RK45}, empat \texttt{rtol}",
          xticks=ukuran, xticklabels=ukuran)
ax[1].minorticks_off()
ax[1].legend(loc="lower left")
fig.savefig("../gambar/bab26_ruangwaktu.pdf")
