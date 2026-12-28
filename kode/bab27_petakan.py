import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
import matplotlib.pyplot as plt

def seragam(xi, eps):
    return xi

def petakan(xi, eps):
    """Jarak ke dinding x = 1 tumbuh secara eksponensial dari eps."""
    a = np.log(1 + 1 / eps)
    return 1 - eps * np.expm1(a * (1 - xi))

def f(t, u, dx, dc, eps):
    """u_t + u_x = eps u_xx; u(0) = 0, u(1) = 1; grid tak seragam."""
    um = np.roll(u, 1)
    um[0] = 0.0                        # nilai dinding kiri
    g = eps * (u - um) / dc[:-1]
    q = 0.5 * (u + um) - g             # flux di sisi kiri sel
    q[0] = 0.0 - eps * u[0] / dc[0]
    qp = np.roll(q, -1)
    qp[-1] = 1.0 - eps * (1.0 - u[-1]) / dc[-1]
    return -(qp - q) / dx

def tunak(x, eps):
    """(exp((x-1)/eps) - exp(-1/eps)) / (1 - exp(-1/eps))."""
    return (np.exp((x - 1) / eps) - np.exp(-1 / eps)) / -np.expm1(
        -1 / eps)

def jalankan(N, eps, peta):
    """Sampai t = 6, jauh sesudah keadaan awal keluar dari domain."""
    s = peta(np.arange(N + 1) / N, eps)          # sisi sel
    x, dx = 0.5 * (s[1:] + s[:-1]), np.diff(s)
    dc = np.diff(np.r_[0.0, x, 1.0])             # jarak antar pusat
    pola = diags([1, 1, 1], [-1, 0, 1], shape=(N, N))
    sol = solve_ivp(f, (0, 6), x, method="BDF", args=(dx, dc, eps),
                    jac_sparsity=pola, rtol=1e-8, atol=1e-10)
    u = sol.y[:, -1]
    return x, u, np.abs(u - tunak(x, eps)).max(), dx.min()

print("eps = 1e-3: galat maksimum")
print("    N   seragam  orde   berpetakan  orde   dx terkecil")
eps, lama, simpan = 1e-3, np.full(2, np.nan), {}
for N in (32, 64, 128, 256, 512):
    hasil = [jalankan(N, eps, p) for p in (seragam, petakan)]
    simpan[N] = hasil
    e = np.array([h[2] for h in hasil])
    o = np.log2(lama / e)
    print(f"{N:5d}   {e[0]:.1e} {o[0]:5.2f}    {e[1]:.1e}  {o[1]:5.2f}"
          f"    {hasil[1][3]:.1e}")
    lama = e
print("N = 64, lapisan makin tipis")
sapuan = []
for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
    e = [jalankan(64, eps, p)[2] for p in (seragam, petakan)]
    sapuan.append((eps, *e))
    print(f"  eps = {eps:.0e}   seragam {e[0]:.1e}   "
          f"berpetakan {e[1]:.1e}")

# Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.0),
                       width_ratios=(1, 1.1, 1))
xi = np.linspace(0, 1, 17)
xh = np.linspace(0, 1, 300)
ax[0].plot(xh, petakan(xh, 1e-3), "C0", lw=0.9)
ax[0].plot(0 * xi, petakan(xi, 1e-3), "k_", ms=6, mew=0.6,
           clip_on=False)
ax[0].plot(xi, 0 * xi, "k|", ms=6, mew=0.6, clip_on=False)
ax[0].set(xlabel=r"$\xi$", ylabel="$x$", title="peta", xlim=(0, 1),
          ylim=(0, 1.02), xticks=[0, 1], yticks=[0, 1])
(xs, us, *_), (xp, up, *_) = simpan[64]
d = np.logspace(-5, 0, 400)
ax[1].semilogx(d, tunak(1 - d, 1e-3), "k", lw=0.7)
ax[1].semilogx(1 - xs, us, "C0.-", lw=0.5, ms=3)
ax[1].semilogx(1 - xp, up, "C3o", ms=2)
ax[1].set(xlabel="$1-x$", title="$N=64$, $\\varepsilon=10^{-3}$",
          ylabel="$u$", ylim=(-1.15, 1.25))
sapuan = np.array(sapuan)
ax[2].loglog(sapuan[:, 0], sapuan[:, 1], "o-", ms=3, label="seragam")
ax[2].loglog(sapuan[:, 0], sapuan[:, 2], "C3o-", ms=3,
             label="berpetakan")
ax[2].set(xlabel=r"$\varepsilon$", title="galat, $N=64$",
          ylim=(1e-4, 1e6))
ax[2].legend()
fig.savefig("../gambar/bab27_petakan.pdf")
