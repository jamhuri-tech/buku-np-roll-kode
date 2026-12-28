import numpy as np
from scipy.fft import dst, idst
import matplotlib.pyplot as plt

def lap_log(p, h, dalam, luar):
    """p_ss + p_thth di s = ln r; dalam, luar: nilai di kedua tepi."""
    pm, pp = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    pm[0], pp[-1] = dalam, luar
    km, kp = np.roll(p, 1, axis=1), np.roll(p, -1, axis=1)
    return (pm + pp + km + kp - 4 * p) / h**2

def laplace_log(n, Nt, dalam, luar):
    """Selesaikan lap_log = 0 dengan FFT di theta dan DST di s."""
    h = 2 * np.pi / Nt
    b = -lap_log(np.zeros((n, Nt)), h, dalam, luar)
    i, m = np.arange(1, n + 1)[:, None], np.arange(Nt // 2 + 1)
    simbol = -(4 * np.sin(i * np.pi / (2 * (n + 1)))**2
               + 4 * np.sin(m * h / 2)**2) / h**2
    c = np.fft.rfft(dst(b, type=1, axis=0), axis=1) / simbol
    return idst(np.fft.irfft(c, Nt, axis=1), type=1, axis=0)

def eksak(r, th, g):
    """Fungsi aliran di sekitar silinder satuan, sirkulasi g."""
    return (r - 1 / r) * np.sin(th) + g / (2 * np.pi) * np.log(r)

def aliran(Nt, g, r_luar=20.0):
    """Medan psi, jari-jari, laju di permukaan, dan gaya (x, y)."""
    h = 2 * np.pi / Nt
    n = round(np.log(r_luar) / h) - 1
    th = np.arange(Nt) * h
    r = np.exp(np.arange(1, n + 1) * h)
    p = laplace_log(n, Nt, 0.0, eksak(np.exp((n + 1) * h), th, g))
    laju = (4 * p[0] - p[1]) / (2 * h)
    tekan = -laju**2 / 2
    gaya = -h * np.array([np.sum(tekan * np.cos(th)),
                          np.sum(tekan * np.sin(th))])
    return p, r, th, laju, gaya

g = 5.0
rng = np.random.default_rng(2)
d, l = rng.standard_normal((2, 32))
p = laplace_log(20, 32, d, l)
sisa = np.abs(lap_log(p, 2 * np.pi / 32, d, l)).max()
print(f"sisa lap_log untuk data batas acak: {sisa:.0e}")
print("aliran potensial, 1 < r < 20, sirkulasi 5")
print("   Nt   Ns   galat psi  orde   galat laju  orde   seret"
      "    angkat")
lama = None
for Nt in (32, 64, 128, 256):
    p, r, th, laju, gaya = aliran(Nt, g)
    e = np.array([np.abs(p - eksak(r[:, None], th, g)).max(),
                  np.abs(laju - 2 * np.sin(th) - g / 2 / np.pi).max()])
    o = ["  - "] * 2 if lama is None else [
        f"{v:.2f}" for v in np.log2(lama / e)]
    lama = e
    print(f"  {Nt:3d}  {r.size:3d}   {e[0]:.2e}   {o[0]}   {e[1]:.2e}"
          f"    {o[1]}   {abs(gaya[0]):.0e}   {gaya[1]:.5f}")

fig, axs = plt.subplots(1, 3, figsize=(4.843, 1.95),
                        width_ratios=[1, 1, 1.15])
p, r, th, laju, _ = aliran(32, 0.0)
t32 = np.degrees(th)
tt = np.append(th, 2 * np.pi)
rr = np.append(1.0, r)
for q in rr:
    axs[0].plot(q * np.cos(tt), q * np.sin(tt), "-", color="0.6", lw=0.4)
for t in th:
    axs[0].plot(rr * np.cos(t), rr * np.sin(t), "-", color="0.6", lw=0.4)
p, r, th, _, _ = aliran(128, g)
tt = np.append(th, 2 * np.pi)
pp = np.vstack([0 * tt, np.c_[p, p[:, 0]]])
rr = np.append(1.0, r)[:, None]
axs[1].contour(rr * np.cos(tt), rr * np.sin(tt), pp,
               np.arange(-6, 9, 0.5), colors="C0", linewidths=0.6,
               linestyles="-")
s = np.linspace(0, 2 * np.pi, 200)
for ax, l in zip(axs, (4, 3)):
    ax.fill(np.cos(s), np.sin(s), color="0.8")
    ax.set(aspect="equal", xlim=(-l, l), ylim=(-l, l), xlabel="$x$",
           xticks=[-l, 0, l], yticks=[-l, 0, l])
axs[0].set_ylabel("$y$")
axs[2].plot(np.degrees(s), 1 - (2 * np.sin(s))**2, "k-", lw=0.8,
            label="eksak")
axs[2].plot(t32, 1 - laju**2, "C3o", ms=2.5,
            label="$N_\\theta=32$")
axs[2].set(xlim=(0, 360), xticks=[0, 180, 360], ylim=(-3.4, 2.4),
           xlabel=r"$\theta$ (derajat)", ylabel="koefisien tekanan")
axs[2].legend(loc="upper center", ncols=2, handlelength=1,
              columnspacing=0.8, handletextpad=0.4)
fig.savefig("../gambar/bab21_aliran.pdf")
