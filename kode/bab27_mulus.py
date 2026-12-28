import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def segi(x):
    """Tangga: loncat di 1 dan 2.5."""
    return np.where((x > 1) & (x < 2.5), 1.0, 0.0)

def tenda(x):
    """Kontinu, turunan pertamanya meloncat."""
    return np.maximum(0, 1 - np.abs(x - 2) / 1.2)

def lonceng(x):
    """Turunan ketiganya meloncat di tepi."""
    s = np.clip(np.abs(x - 2) / 1.2, 0, 1)
    return (1 - s**2)**3

def halus(x):
    return np.exp(np.sin(x - 2) - 1)

def geser(u, a):
    """u(x - a) lewat FFT: solusi eksak transport semidiskret."""
    N = len(u)
    k = np.arange(N // 2 + 1)
    v = np.fft.rfft(u) * np.exp(-1j * k * a)
    if N % 2 == 0:
        v[-1] = v[-1].real
    return np.fft.irfft(v, N)

def van_leer(a, b):
    """Limiter van Leer: rata-rata harmonik 2ab / (a + b) jika ab > 0."""
    ab = a * b
    return np.where(ab > 0, 2 * ab / np.where(ab > 0, a + b, 1.0), 0.0)

def f(t, u, dx):
    """u_t + u_x = 0, MUSCL van Leer, periodik."""
    s = van_leer(u - np.roll(u, 1), np.roll(u, -1) - u)
    q = u + 0.5 * s                    # nilai di sisi kanan sel
    return -(q - np.roll(q, 1)) / dx

data = {"tangga": segi, "tenda": tenda, "lonceng": lonceng,
        "halus": halus}

def galat(u0, N, a, n=20):
    """Galat rata-rata sesudah geseran a, untuk n letak awal data."""
    x, e = 2 * np.pi * np.arange(N) / N, []
    for z in 0.37 * np.arange(n):
        d = geser(u0((x - z) % (2 * np.pi)), a)
        e.append(np.abs(d - u0((x - z - a) % (2 * np.pi))).mean())
    return np.mean(e)

ta, Ns = 1.7, (32, 64, 128, 256, 512)
print("transport spektral sampai t = 1.7: galat rata-rata dan orde")
print("            " + " ".join(f"{N:7d}" for N in Ns) + "   orde")
hasil = {}
for nama, u0 in data.items():
    e = hasil[nama] = np.array([galat(u0, N, ta) for N in Ns])
    print(f"  {nama:9s} " + " ".join(f"{q:.1e}" for q in e)
          + (f"   {np.log2(e[0] / e[-1]) / 4:.2f}" if nama != "halus"
             else "      -"))

N = 128
x = 2 * np.pi * np.arange(N) / N
u = segi(x)
print(f"tangga, N = {N}: galat maksimum satu putaran penuh "
      f"{np.abs(geser(u, 2 * np.pi) - u).max():.0e}")
sp, eks = geser(u, ta), segi((x - ta) % (2 * np.pi))
vl = solve_ivp(f, (0, ta), u, args=(2 * np.pi / N,), rtol=1e-6,
               atol=1e-8).y[:, -1]
print(f"pada t = 1.7: FFT {sp.min():.3f} sampai {sp.max():.3f}, "
      f"van Leer {vl.min():.3f} sampai {vl.max():.3f}")
print("lonjakan FFT terbesar di atas 1:")
for M in (128, 1024):
    u1 = segi(2 * np.pi * np.arange(M) / M)
    a = ta + np.linspace(0, 2 * np.pi / M, 17)
    print(f"  N = {M:4d}   {max(geser(u1, q).max() for q in a) - 1:.3f}")

# Gambar
fig, ax = plt.subplots(1, 2, figsize=(4.843, 2.1), width_ratios=(1.2, 1))
xh = np.linspace(0, 2 * np.pi, 4000)
ax[0].plot(xh, segi((xh - ta) % (2 * np.pi)), "k", lw=0.7, label="eksak")
ax[0].plot(x, sp, "C1", lw=0.9, label="FFT")
ax[0].plot(x, vl, "C0", lw=0.9, label="van Leer")
ax[0].set(xlabel="$x$", title="tangga, $N=128$, $t=1.7$",
          xlim=(1.5, 6.28), ylim=(-0.25, 1.55))
ax[0].legend(ncols=3, loc="upper center", columnspacing=1.0)
for (nama, e), gaya in zip(hasil.items(), ("v-", "^-", "s-", "o-")):
    ax[1].loglog(Ns, np.maximum(e, 1e-17), gaya, ms=3, label=nama)
ax[1].set(xlabel="$N$", title="galat rata-rata", xticks=Ns[::2],
          xticklabels=Ns[::2])
ax[1].minorticks_off()
ax[1].legend(loc="center", bbox_to_anchor=(0.5, 0.27), ncols=2,
             columnspacing=1.0)
fig.savefig("../gambar/bab27_mulus.pdf")
