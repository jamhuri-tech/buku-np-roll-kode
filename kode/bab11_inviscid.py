import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def f_kons(t, u, dx):
    """Burgers u_t = -(u^2/2)_x, beda sentral bentuk konservatif."""
    return -ux(0.5 * u**2, dx)

def f_simetri(t, u, dx):
    """Burgers bentuk simetri-miring: (u^2)_x/3 + u u_x/3."""
    return -(ux(u**2, dx) + u * ux(u, dx)) / 3

def eksak(x, t, iterasi=60):
    """Solusi entropi Burgers untuk u0 = sin x di [0, 2 pi)."""
    s = np.where(x <= np.pi, x, 2 * np.pi - x)   # simetri ganjil
    atas = np.pi
    if t > 1:   # karakteristik dari (atas, pi) sudah masuk ke kejut
        atas = brentq(lambda z: np.pi - z - t * np.sin(z),
                      0, np.pi - 1e-12)
    bawah = np.zeros_like(s)
    puncak = np.full_like(s, atas)
    for _ in range(iterasi):          # bagi dua: s = z + t sin z
        z = 0.5 * (bawah + puncak)
        kiri = z + t * np.sin(z) < s
        bawah = np.where(kiri, z, bawah)
        puncak = np.where(kiri, puncak, z)
    w = np.sin(0.5 * (bawah + puncak))
    w = np.where(np.isclose(x, np.pi), 0.0, w)    # tengah kejut
    return np.where(x <= np.pi, w, -w)

def variasi_total(u):
    """TV(u) = sum |u_{j+1} - u_j| (periodik)."""
    return np.abs(np.roll(u, -1) - u).sum()

L, N, t_akhir = 2 * np.pi, 200, 2.0
dx = L / N
x = np.arange(N) * dx
t_eval = np.linspace(0, t_akhir, 401)
opsi = dict(method="DOP853", rtol=1e-8, atol=1e-10, t_eval=t_eval)
hasil = {nama: solve_ivp(fn, (0, t_akhir), np.sin(x), args=(dx,),
                         **opsi)
         for nama, fn in (("konservatif", f_kons),
                          ("simetri", f_simetri))}

print("sebelum t_b = 1: galat maks terhadap karakteristik, N = 200")
for t in (0.5, 0.8, 0.9):
    k = np.searchsorted(t_eval, t)
    g = [np.abs(s.y[:, k] - eksak(x, t)).max() for s in hasil.values()]
    gx = np.abs(ux(hasil["konservatif"].y[:, k], dx)).max()
    print(f"  t = {t:.1f}: galat {g[0]:.2e} / {g[1]:.2e}   "
          f"max|u_x| = {gx:6.2f}  (teori {1 / (1 - t):6.2f})")

print("waktu pecah numerik: TV(u) pertama kali > 4 (1 + 1e-3)")
for nama, s in hasil.items():
    tv = np.array([variasi_total(s.y[:, k]) for k in range(s.t.size)])
    i = np.argmax(tv > 4 * (1 + 1e-3))
    print(f"  {nama:11s}: t_b = {s.t[i]:.3f}, TV(t = 2) = {tv[-1]:6.2f}")

print("massa dan energi (dx sum u, dx sum u^2 / 2) di t = 2")
e0 = 0.5 * dx * np.sum(np.sin(x)**2)
ue = eksak(x, t_akhir)
print(f"  eksak      : massa {dx * ue.sum():9.1e}, "
      f"energi {0.5 * dx * ue @ ue:.6f} (awal {e0:.6f})")
for nama, s in hasil.items():
    u = s.y[:, -1]
    print(f"  {nama:11s}: massa {dx * u.sum():9.1e}, "
          f"energi {0.5 * dx * u @ u:.6f}, nfev {s.nfev}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
xe = np.linspace(0, L, 2001)
for k, t in enumerate((0.5, 1.0, 1.5)):
    i = np.searchsorted(t_eval, t)
    axs[0].plot(x, hasil["konservatif"].y[:, i], lw=0.6, color=f"C{k}")
    axs[0].plot(xe, eksak(xe, t), "k", lw=0.5, ls="--")
    axs[0].text(np.pi + 0.15, 0.8 - 0.25 * k, f"$t={t}$", color=f"C{k}")
axs[0].set(xlabel="$x$", ylabel="$u$", xlim=(np.pi - 1.6, np.pi + 1.6),
           ylim=(-1.6, 1.6))
ee = [0.5 * dx * np.sum(eksak(x, t)**2) for t in t_eval]
axs[1].plot(t_eval, ee, "k--", lw=0.8, label="eksak")
for nama, s in hasil.items():
    axs[1].plot(s.t, 0.5 * dx * np.sum(s.y**2, axis=0), lw=0.8,
                label=nama)
axs[1].axvline(1.0, color="0.6", lw=0.5)
axs[1].set(xlabel="$t$", ylabel="energi $e_h$", ylim=(0.9, 1.75))
axs[1].legend(loc="lower left")
fig.savefig("../gambar/bab11_inviscid.pdf")
