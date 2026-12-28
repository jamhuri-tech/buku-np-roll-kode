import numpy as np
from math import factorial
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from scipy.special import eval_hermite
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def uxx_d(u, dx):
    """u_xx dengan Dirichlet homogen u = 0, titik dalam."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 0.0
    up[-1] = 0.0
    return (up - 2 * u + um) / dx**2

def hamilton(u, dx, v):
    """Operator h u = -u_xx / 2 + v u (v array real per titik)."""
    return -0.5 * uxx_d(u, dx) + v * u

def tingkat(ell, N, v_fungsi, k):
    """k tingkat energi terendah di [-ell, ell], u(+-ell) = 0."""
    dx = 2 * ell / N
    x = -ell + np.arange(1, N) * dx
    v = v_fungsi(x)
    n = x.size
    H = LinearOperator((n, n), dtype=float,
                       matvec=lambda u: hamilton(u, dx, v))
    sigma = v.min() - 1.0             # di bawah semua tingkat
    luar = -0.5 / dx**2 * np.ones(n - 1)
    Hm = sparse.diags([luar, 1 / dx**2 + v - sigma, luar], [-1, 0, 1])
    lu = splu(Hm.tocsc())
    Op = LinearOperator((n, n), dtype=float, matvec=lu.solve)
    e, V = eigsh(H, k=k, sigma=sigma, OPinv=Op,
                 v0=np.random.default_rng(0).random(n))
    urut = np.argsort(e)
    return x, v, e[urut], V[:, urut] / np.sqrt(dx)

print("sumur tak hingga [-1, 1]: e_n / (n^2 pi^2 / 8) - 1")
x, v, e, V = tingkat(1.0, 200, np.zeros_like, 4)
n = np.arange(1, 5)
print("  N = 200:", np.round(e / (n**2 * np.pi**2 / 8) - 1, 7))

def sumur_hingga(a, v0):
    """Tingkat terikat eksak: z tan z = r (genap), -z cot z = r."""
    z0 = a * np.sqrt(2 * v0)
    r = lambda z: np.sqrt(z0**2 - z**2)
    genap = lambda z: z * np.sin(z) - r(z) * np.cos(z)
    ganjil = lambda z: -z * np.cos(z) - r(z) * np.sin(z)
    z, j = [], 0
    while j * np.pi / 2 < z0:
        g = genap if j % 2 == 0 else ganjil
        z.append(brentq(g, j * np.pi / 2 + 1e-12,
                        min((j + 1) * np.pi / 2, z0)))
        j += 1
    return np.array(z)**2 / (2 * a**2)

a, v0, ell = 1.0, 10.0, 8.0
e_eksak = sumur_hingga(a, v0)
print(f"\nsumur hingga a = {a}, v0 = {v0}: e_n eksak =",
      np.round(e_eksak, 6))

def v_rata(x):
    """v = 0 di |x| < a, v0 di luar, v0 / 2 tepat di loncatan."""
    v = np.where(np.abs(x) < a, 0.0, v0)
    v[np.isclose(np.abs(x), a)] = v0 / 2
    return v

def v_tanpa(x):
    """Sama, tetapi titik loncatan diberi v0 (tanpa rata-rata)."""
    return np.where(np.abs(x) < a, 0.0, v0)

print("    N   galat e_0 (rata)  orde   galat e_0 (tanpa)  orde")
lama = None
for N in (80, 160, 320, 640, 1280):
    g = [np.abs(tingkat(ell, N, vf, 3)[2][0] - e_eksak[0])
         for vf in (v_rata, v_tanpa)]
    o = ["    "] * 2 if lama is None else \
        [f"{np.log2(lama[i] / g[i]):4.2f}" for i in range(2)]
    print(f"  {N:4d}     {g[0]:.3e}     {o[0]}      {g[1]:.3e}"
          f"     {o[1]}")
    lama = g
for ell_ in (8.0, 16.0):
    e = tingkat(ell_, int(80 * ell_), v_rata, 5)[2]
    print(f"ell = {ell_:4.1f}: e_0..e_4 =", np.round(e, 4))

print("\nosilator v = x^2 / 2, [-10, 10]: e_n - (n + 1/2)")

def hermite(x, n):
    """Fungsi Hermite ternormalisasi (fungsi eigen osilator)."""
    c = 1 / np.sqrt(2**n * factorial(n) * np.sqrt(np.pi))
    return c * eval_hermite(n, x) * np.exp(-x**2 / 2)

k, lama = 6, None
print("    N       e_0 - 1/2     e_5 - 11/2   orde_0   |phi_5 - eksak|")
for N in (100, 200, 400, 800):
    x, v, e, V = tingkat(10.0, N, lambda x: 0.5 * x**2, k)
    d = e - (np.arange(k) + 0.5)
    v5 = V[:, 5] * np.sign(V[:, 5] @ hermite(x, 5))
    ef = np.abs(v5 - hermite(x, 5)).max()
    orde = "    " if lama is None else f"{np.log2(lama / d[0]):4.2f}"
    print(f"  {N:4d}   {d[0]:+.3e}   {d[5]:+.3e}    {orde}"
          f"     {ef:.2e}")
    lama = d[0]
dx = 20.0 / N
print(f"N = 800: sum |phi_n|^2 dx = {np.sum(V**2, axis=0)[0] * dx:.12f}")

def ganda(x, tinggi):
    """Sumur ganda v = tinggi (x^2 - 1)^2, minimum di x = +-1."""
    return tinggi * (x**2 - 1)**2

print("\nsumur ganda: pemisahan tingkat e_1 - e_0")
print("  tinggi    e_0        e_1      e_1 - e_0  beda N/2N    s     WKB")
tinggi = np.array([8.0, 12.0, 16.0, 20.0, 24.0])
pisah, s = [], []
xh = np.linspace(-1, 1, 4001)
for t in tinggi:
    e = tingkat(5.0, 1000, lambda x: ganda(x, t), 2)[2]
    e2 = tingkat(5.0, 2000, lambda x: ganda(x, t), 2)[2]
    beda = abs((e2[1] - e2[0]) / (e[1] - e[0]) - 1)
    akar = np.sqrt(np.maximum(2 * (ganda(xh, t) - e2[0]), 0))
    s.append(np.trapezoid(akar, xh))     # aksi di bawah penghalang
    wkb = np.sqrt(8 * t) / np.pi * np.exp(-s[-1])
    print(f"  {t:5.1f}   {e2[0]:.6f}   {e2[1]:.6f}  {e2[1] - e2[0]:.3e}"
          f"  {beda:.1e}  {s[-1]:.3f}  {wkb:.3e}")
    pisah.append(e2[1] - e2[0])
kemiringan = np.polyfit(s, np.log(pisah), 1)[0]
print(f"kemiringan ln(e_1 - e_0) terhadap s = {kemiringan:.3f}")
s = np.array(s)

fig, (ax1, ax2) = plt.subplots(1, 2)
x, v, e, V = tingkat(ell, 640, v_rata, 3)
ax1.plot(x, v, "k", lw=0.7)
for j in range(3):
    ax1.axhline(e[j], color="0.7", lw=0.5)
    ax1.plot(x, e[j] + 1.5 * V[:, j], color=f"C{j}")
ax1.set_xlim(-3, 3)
ax1.set_ylim(-0.5, 11.5)
ax1.set_xlabel("$x$")
ax1.set_ylabel(r"$e_n+1.5\,\varphi_n(x)$")
x, v, e, V = tingkat(10.0, 800, lambda x: 0.5 * x**2, k)
ax2.plot(x, v, "k", lw=0.7)
for j in range(4):
    v1 = V[:, j] * np.sign(V[:, j] @ hermite(x, j))
    ax2.axhline(e[j], color="0.7", lw=0.5)
    ax2.plot(x, e[j] + v1, color=f"C{j}")
ax2.set_xlim(-4.5, 4.5)
ax2.set_ylim(0, 5)
ax2.set_xlabel("$x$")
ax2.set_ylabel(r"$e_n+\varphi_n(x)$")
fig.savefig("../gambar/bab14_sumur.pdf")

fig, (ax1, ax2) = plt.subplots(1, 2)
x, v, e, V = tingkat(5.0, 2000, lambda x: ganda(x, 12.0), 2)
ax1.plot(x, v, "k", lw=0.7)
for j, nama in ((0, "genap"), (1, "ganjil")):
    v1 = V[:, j] * np.sign(V[:, j] @ (x > 0))
    ax1.plot(x, e[0] + 1.2 * v1, color=f"C{j}", label=nama)
ax1.axhline(e[0], color="0.7", lw=0.5)
ax1.set_xlim(-2.2, 2.2)
ax1.set_ylim(-0.3, 16)
ax1.set_xlabel("$x$")
ax1.set_ylabel(r"$e_0+1.2\,\varphi_n(x)$")
ax1.legend(loc="upper center", ncol=2)
ax2.semilogy(s, pisah, "o", ms=3, label="eigsh")
ax2.semilogy(s, np.sqrt(8 * tinggi) / np.pi * np.exp(-s), "k:",
             label="WKB")
ax2.legend()
ax2.set_xlabel("$s$")
ax2.set_ylabel(r"$e_1-e_0$")
fig.savefig("../gambar/bab14_ganda.pdf")
