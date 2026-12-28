import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def ux(u, dx):
    """Turunan pertama central difference, batas periodik."""
    return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

def uxxx(u, dx):
    """Turunan ketiga central difference orde 2, periodik."""
    return (np.roll(u, -2) - 2 * np.roll(u, -1)
            + 2 * np.roll(u, 1) - np.roll(u, 2)) / (2 * dx**3)

def f(t, u, dx):
    """KdV u_t = -6 u u_x - u_xxx; u u_x bentuk Zabusky--Kruskal."""
    rata = (np.roll(u, -1) + u + np.roll(u, 1)) / 3
    return -6 * rata * ux(u, dx) - uxxx(u, dx)

def f_spektral(t, y, k):
    """KdV untuk v = exp(-i k^3 t) uhat, disimpan sebagai kompleks."""
    putar = np.exp(1j * k**3 * t)
    u = np.fft.irfft(putar * y)
    return -3j * k * np.conj(putar) * np.fft.rfft(u**2)

def soliton(x, t, c, x0, L):
    """Soliton (c/2) sech^2(sqrt(c) (x - c t - x0) / 2), periodik."""
    s = (x - c * t - x0 + L / 2) % L - L / 2
    return 0.5 * c / np.cosh(0.5 * np.sqrt(c) * s)**2

def turunan(u, L, n=1):
    """Turunan ke-n lewat FFT; mode Nyquist dibuang bila n ganjil."""
    k = 2 * np.pi / L * np.arange(len(u) // 2 + 1)
    d = (1j * k)**n * np.fft.rfft(u)
    if n % 2:
        d[-1] = 0.0
    return np.fft.irfft(d)

# 1. Satu turunan dari exp(sin x)
print("turunan exp(sin x), galat maksimum")
print("   N   np.roll   FFT")
Ns, e_turun = (4, 8, 12, 16, 20, 24, 32, 48, 64), []
for N in Ns:
    x = 2 * np.pi * np.arange(N) / N
    u, d = np.exp(np.sin(x)), np.cos(x) * np.exp(np.sin(x))
    e_turun.append([np.abs(ux(u, 2 * np.pi / N) - d).max(),
                    np.abs(turunan(u, 2 * np.pi) - d).max()])
    print(f"{N:4d}   {e_turun[-1][0]:.1e}   {e_turun[-1][1]:.1e}")

# 2. Soliton KdV
L, c, x0, ta = 60.0, 1.0, 20.0, 10.0
opsi = dict(method="DOP853", rtol=1e-11, atol=1e-13)
print("soliton KdV pada t = 10, galat maksimum")
print("   N   np.roll   nfev      FFT      nfev")
e_kdv = []
for N in (64, 96, 128, 192, 256):
    dx = L / N
    x = np.arange(N) * dx
    u0, ue = soliton(x, 0, c, x0, L), soliton(x, ta, c, x0, L)
    a = solve_ivp(f, (0, ta), u0, args=(dx,), **opsi)
    k = 2 * np.pi / L * np.arange(N // 2 + 1)
    k[-1] = 0.0                        # mode Nyquist tidak punya arah
    b = solve_ivp(f_spektral, (0, ta), np.fft.rfft(u0), args=(k,), **opsi)
    ub = np.fft.irfft(np.exp(1j * k**3 * ta) * b.y[:, -1])
    e_kdv.append([N, np.abs(a.y[:, -1] - ue).max(),
                  np.abs(ub - ue).max()])
    print(f"{N:4d}   {e_kdv[-1][1]:.1e}  {a.nfev:6d}   "
          f"{e_kdv[-1][2]:.1e}  {b.nfev:6d}")
    if N == 128:
        simpan = x, a.y[:, -1], ub, ue
e_kdv = np.array(e_kdv)
butuh = e_kdv[-1, 0] * np.sqrt(e_kdv[-1, 1] / e_kdv[2, 2])
print(f"np.roll perlu N sekitar {butuh:.0f} untuk galat FFT pada N = 128")

# Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.0))
ax[0].semilogy(Ns, np.array(e_turun)[:, 0], "o-", ms=3, label="np.roll")
ax[0].semilogy(Ns, np.array(e_turun)[:, 1], "s-", ms=3, label="FFT")
ax[0].set(title=r"turunan $e^{\sin x}$", xlabel="$N$",
          ylabel="galat maksimum")
ax[0].legend()
x, a, b, ue = simpan
ax[1].plot(x, ue, "k", lw=0.7, label="eksak")
ax[1].plot(x, a, "C0", lw=0.8, label="np.roll")
ax[1].plot(x[::2], b[::2], "C1s", ms=1.8, label="FFT")
ax[1].set(title="KdV, $N=128$", xlabel="$x$", xlim=(15, 45),
          ylim=(-0.06, 0.98))
ax[1].legend(loc="upper left", handlelength=1.2)
ax[2].loglog(e_kdv[:, 0], e_kdv[:, 1], "o-", ms=3)
ax[2].loglog(e_kdv[:, 0], e_kdv[:, 2], "s-", ms=3)
ax[2].set(title="galat KdV", xlabel="$N$", xticks=[64, 128, 256],
          xticklabels=["64", "128", "256"])
ax[2].minorticks_off()
fig.savefig("../gambar/bab27_spektral.pdf")
