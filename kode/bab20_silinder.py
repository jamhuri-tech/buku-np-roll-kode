import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import LinearOperator, cg
import matplotlib.pyplot as plt

def buka(s0, s1):
    """Bagian ruas yang terbuka; s0, s1 jarak bertanda di ujungnya."""
    t = np.maximum(s0, s1) / np.maximum(abs(s0) + abs(s1), 1e-30)
    return np.where(s0 * s1 < 0, t, 1.0 * (s0 + s1 > 0))

def sel_silinder(nx, ny, h, a, mode):
    """alpha sisi kanan, alpha sisi atas, dan isi v setiap sel.

    Silinder berjari-jari a di pusat setiap petak satuan; mode
    "tangga" memakai mask pusat sel, "terpotong" memakai panjang
    sisi yang terbuka.
    """
    i, k = np.indices((nx, ny)) * h
    jarak = lambda x, y: np.hypot(x % 1 - 0.5, y % 1 - 0.5) - a
    if mode == "tangga":
        m = jarak(i + h / 2, k + h / 2) > 0
        return (1.0 * (m & np.roll(m, -1, axis=0)),
                1.0 * (m & np.roll(m, -1, axis=1)), 1.0 * m)
    s = jarak(i, k)                              # sudut kiri bawah sel
    sx, sy = np.roll(s, -1, axis=0), np.roll(s, -1, axis=1)
    sxy = np.roll(sx, -1, axis=1)
    sub = (np.arange(8) + 0.5) * h / 8
    v = np.mean([jarak(i + p, k + q) > 0 for p in sub for q in sub], 0)
    ax, ay = buka(sx, sxy), buka(sy, sxy)
    sentuh = ax + np.roll(ax, 1, 0) + ay + np.roll(ay, 1, 1) > 0
    return ax, ay, np.where(sentuh, np.maximum(v, 1 / 64), 0.0)

def div_mask(u, ax, ay, h, gx=0.0):
    """div(alpha (grad u + (gx, 0))), periodik, flux di sisi sel."""
    qx = ax * ((np.roll(u, -1, axis=0) - u) / h + gx)
    qy = ay * (np.roll(u, -1, axis=1) - u) / h
    return (qx - np.roll(qx, 1, axis=0) + qy - np.roll(qy, 1, axis=1)) / h

def daya_hantar(N, a, mode):
    """k_efektif / k susunan silinder kedap, dan medan w di petak."""
    h, n = 1 / N, (N, N)
    ax, ay, v = sel_silinder(N, N, h, a, mode)
    d = ax + np.roll(ax, 1, 0) + ay + np.roll(ay, 1, 1)
    p = 1 / np.sqrt(np.where(d > 0, d, 1.0))     # penskalaan diagonal
    A = LinearOperator((N * N, N * N), dtype=float, matvec=lambda z: -(
        p * div_mask(p * z.reshape(n), ax, ay, h)).ravel())
    b = (p * div_mask(np.zeros(n), ax, ay, h, 1.0)).ravel()
    z, info = cg(A, b, rtol=1e-10, maxiter=50 * N)
    if info != 0:
        raise RuntimeError(f"cg tidak konvergen, info = {info}")
    w = p * z.reshape(n)
    qx = ax * ((np.roll(w, -1, axis=0) - w) / h + 1)
    return qx.mean(), w

def rayleigh(a):
    """Deret Rayleigh untuk susunan persegi silinder kedap."""
    c = np.pi * a**2
    return 1 - 2 * c / (1 + c - 0.305827 * c**4
                        / (1 - 1.402958 * c**8) - 0.013362 * c**8)

print("k_efektif / k terhadap deret Rayleigh")
print("   a     N   galat tangga  galat terpotong")
Ns = (16, 32, 64, 128)
for a in (0.2, 0.3, 0.4):
    for N in Ns:
        e = [daya_hantar(N, a, mode)[0] - rayleigh(a)
             for mode in ("tangga", "terpotong")]
        print(f"  {a}  {N:4d}   {e[0]:10.2e}   {e[1]:10.2e}")
    print(f"        acuan {rayleigh(a):.6f}")

def f(t, u, n, ax, ay, v, h, D):
    """Difusi di sela silinder; u konsentrasi di sel aktif."""
    c = np.zeros(n)
    c[v > 0] = u
    return (D * div_mask(c, ax, ay, h)[v > 0]) / v[v > 0]

def pola_mask(ax, ay, aktif):
    """Pola Jacobian: diagonal dan sel yang terhubung sisi terbuka."""
    nomor = np.arange(aktif.size).reshape(aktif.shape)
    J = sparse.identity(aktif.size, format="csr")
    for al, s in ((ax, 0), (ay, 1)):
        ok = al > 0
        T = sparse.csr_matrix(
            (np.ones(ok.sum()), (nomor[ok], np.roll(nomor, -1, s)[ok])),
            shape=J.shape)
        J = J + T + T.T
    k = nomor[aktif]
    return J[k][:, k]

a, D, N, petak = 0.4, 1.0, 20, 24
h, n = 1 / N, (petak * N, N)
ax, ay, v = sel_silinder(*n, h, a, "terpotong")
aktif = v > 0
x = (np.arange(n[0]) + 0.5) * h - petak / 2
c0 = np.repeat(np.exp(-x**2 / 2)[:, None], N, axis=1)
t_eval = np.linspace(0, 8, 9)
sol = solve_ivp(f, (0, 8), c0[aktif], method="BDF", t_eval=t_eval,
                args=(n, ax, ay, v, h, D), rtol=1e-6, atol=1e-9,
                jac_sparsity=pola_mask(ax, ay, aktif))
bobot = v[aktif] * h**2
letak = np.repeat(x[:, None], N, axis=1)[aktif]
massa = bobot @ sol.y
ragam = (bobot * letak**2) @ sol.y / massa
bebas = v.mean()
semu = daya_hantar(N, a, "terpotong")[0] / bebas
print(f"difusi di sela silinder, a = {a}, N = {N}, "
      f"nfev = {sol.nfev}")
print(f"  bagian ruang terbuka {bebas:.4f} (eksak "
      f"{1 - np.pi * a**2:.4f})")
print(f"  perubahan massa relatif {np.ptp(massa) / massa[0]:.0e}")
print(f"  D semu dari ragam {(ragam[-1] - ragam[4]) / 8:.5f}, "
      f"dari petak {semu:.5f}, Rayleigh "
      f"{rayleigh(a) / (1 - np.pi * a**2):.5f}")

fig = plt.figure(figsize=(4.843, 2.9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.5])
ax1 = fig.add_subplot(gs[0, :])
c = np.full(n, np.nan)
c[aktif] = sol.y[:, 2]
c[v < 0.5] = np.nan
pc = ax1.pcolormesh(x, (np.arange(N) + 0.5) * h, c.T, cmap="viridis",
                    shading="nearest", rasterized=True)
ax1.set(aspect="equal", xlim=(-6, 6), yticks=[0, 1], xlabel="$x$",
        ylabel="$y$", title="$u(x,y,2)$")
fig.colorbar(pc, ax=ax1, shrink=0.9)
ax2 = fig.add_subplot(gs[1, 0])
for j, t in ((0, 0), (2, 2), (8, 8)):
    c = np.zeros(n)
    c[aktif] = sol.y[:, j]
    rata = (c * v).reshape(petak, -1).sum(1) \
        / v.reshape(petak, -1).sum(1)
    xp = np.arange(petak) - petak / 2 + 0.5
    s2 = ragam[0] + 2 * semu * t
    xx = np.linspace(-12, 12, 300)
    ax2.plot(xp, rata, "o", ms=2.2, color=f"C{j % 5}")
    ax2.plot(xx, np.sqrt(ragam[0] / s2) * np.exp(-xx**2 / 2 / s2),
             "-", lw=0.8, color=f"C{j % 5}", label=f"$t={t}$")
ax2.set(xlabel="$x$", ylabel="rata-rata per petak", xlim=(-10, 10))
ax2.legend()
ax3 = fig.add_subplot(gs[1, 1])
N = 64
kef, w = daya_hantar(N, a, "terpotong")
i, k = (np.indices((N, N)) + 0.5) / N
phi = np.where(np.hypot(i - 0.5, k - 0.5) > a, w + i, np.nan)
ax3.contour(i, k, phi, levels=20, colors="C0", linewidths=0.6)
s = np.linspace(0, 2 * np.pi, 200)
ax3.fill(0.5 + a * np.cos(s), 0.5 + a * np.sin(s), color="0.7")
ax3.set(aspect="equal", xlabel="$x$", ylabel="$y$", xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1], xlim=(0, 1), ylim=(0, 1))
fig.savefig("../gambar/bab20_silinder.pdf")
