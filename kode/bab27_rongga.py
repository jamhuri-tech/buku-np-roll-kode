import numpy as np
import sympy as sp
from scipy.fft import dctn, idctn
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def maju(w, h, ax):
    """(w[i+1] - w[i]) / h: dari sisi ke pusat sel."""
    return (np.roll(w, -1, axis=ax) - w) / h

def mundur(w, h, ax):
    """(w[i] - w[i-1]) / h: dari pusat ke sisi sel."""
    return (w - np.roll(w, 1, axis=ax)) / h

def divergensi(u, v, h):
    return maju(u, h, 0) + maju(v, h, 1)

def simbol_neumann(N, h):
    """Nilai eigen Laplacian 5 titik Neumann pada basis kosinus."""
    lam = (2 * np.cos(np.pi * np.arange(N) / N) - 2) / h**2
    s = lam[:, None] + lam
    s[0, 0] = 1.0
    return s

def tekanan(d, simbol):
    """Selesaikan lap p = d, dp/dn = 0, rata-rata p nol."""
    p = dctn(d, type=2) / simbol
    p[0, 0] = 0.0
    return idctn(p, type=2)

def proyeksi(a, b, h, simbol):
    """Buang bagian gradien dari (a, b); kembalikan juga p."""
    p = tekanan(divergensi(a, b, h), simbol)
    a, b = a - mundur(p, h, 0), b - mundur(p, h, 1)
    a[0], b[:, 0] = 0.0, 0.0           # dinding: tanpa aliran tembus
    return a, b, p

def lap_sisi(u, h, g0, g1, ax):
    """Laplacian u; ax sumbu singgung dengan data dinding g0, g1."""
    um, up = np.roll(u, 1, axis=ax), np.roll(u, -1, axis=ax)
    w = np.moveaxis(u, ax, 0)
    np.moveaxis(um, ax, 0)[0] = 2 * g0 - w[0]
    np.moveaxis(up, ax, 0)[-1] = 2 * g1 - w[-1]
    n = 1 - ax                         # sumbu normal: dinding = entri 0
    return (um + up + np.roll(u, 1, axis=n) + np.roll(u, -1, axis=n)
            - 4 * u) / h**2

def gaya(u, v, h, nu, tutup):
    """Adveksi dan difusi di sisi sel, tanpa tekanan."""
    uc = 0.5 * (u + np.roll(u, -1, axis=0))      # pusat sel
    vc = 0.5 * (v + np.roll(v, -1, axis=1))
    us = 0.5 * (u + np.roll(u, 1, axis=1))       # sudut sel
    vs = 0.5 * (v + np.roll(v, 1, axis=0))
    a = (nu * lap_sisi(u, h, 0.0, tutup, 1)
         - mundur(uc**2, h, 0) - maju(us * vs, h, 1))
    b = (nu * lap_sisi(v, h, 0.0, 0.0, 0)
         - maju(us * vs, h, 0) - mundur(vc**2, h, 1))
    a[0], b[:, 0] = 0.0, 0.0
    return a, b

def f(t, y, h, nu, tutup, simbol, sumber=None, proyeksikan=True):
    """Ruas kanan yang selalu bebas divergensi."""
    N = round(1 / h)
    u, v = y.reshape(2, N, N)
    a, b = gaya(u, v, h, nu, tutup)
    if sumber is not None:
        sa, sb = sumber(t)
        a[1:] += sa[1:]
        b[:, 1:] += sb[:, 1:]
    if proyeksikan:
        a, b, _ = proyeksi(a, b, h, simbol)
    return np.array([a, b]).ravel()

# 1. Tanpa tekanan, divergensi tumbuh
N, h, nu = 32, 1 / 32, 0.01
simbol = simbol_neumann(N, h)
print("divergensi maksimum pada t = 1, N = 32")
for ya, nama in ((False, "tanpa tekanan"), (True, "dengan proyeksi")):
    y = solve_ivp(f, (0, 1), np.zeros(2 * N * N), rtol=1e-6, atol=1e-8,
                  args=(h, nu, 1.0, simbol, None, ya)).y[:, -1]
    d = divergensi(*y.reshape(2, N, N), h)
    print(f"  {nama:16s} {np.abs(d).max():.1e}")

# 2. Solusi manufaktur dengan dinding di keempat sisi
x, y, t = sp.symbols("x y t")
psi = (sp.sin(sp.pi * x) * sp.sin(sp.pi * y))**2 * (1 + x) * sp.cos(t)
U, V = sp.diff(psi, y), -sp.diff(psi, x)
P = sp.cos(sp.pi * x) * sp.cos(2 * sp.pi * y) * sp.cos(2 * t)
nus = sp.Rational(1, 20)

def ruas(w, q):
    return (sp.diff(w, t) + U * sp.diff(w, x) + V * sp.diff(w, y)
            - nus * (sp.diff(w, x, 2) + sp.diff(w, y, 2)) + sp.diff(P, q))

Uf, Vf, Pf, Sa, Sb = (sp.lambdify((x, y, t), e, "numpy", cse=True)
                      for e in (U, V, P, ruas(U, x), ruas(V, y)))
print("manufaktur, nu = 1/20, t = 1")
print("   N   galat u  orde   galat p  orde   div")
lama = None
for N in (16, 32, 64):
    h, simbol = 1 / N, simbol_neumann(N, 1 / N)
    sisi, pusat = np.arange(N) * h, (np.arange(N) + 0.5) * h
    Xu, Yu = np.meshgrid(sisi, pusat, indexing="ij")
    Xv, Yv = np.meshgrid(pusat, sisi, indexing="ij")
    sumber = lambda t: (Sa(Xu, Yu, t), Sb(Xv, Yv, t))
    y0 = np.array([Uf(Xu, Yu, 0), Vf(Xv, Yv, 0)])
    y0 = np.array(proyeksi(*y0, h, simbol)[:2]).ravel()
    sol = solve_ivp(f, (0, 1), y0, rtol=1e-7, atol=1e-9,
                    args=(h, 0.05, 0.0, simbol, sumber))
    u, v = sol.y[:, -1].reshape(2, N, N)
    a, b = gaya(u, v, h, 0.05, 0.0)
    sa, sb = sumber(1.0)
    a[1:] += sa[1:]
    b[:, 1:] += sb[:, 1:]
    p = proyeksi(a, b, h, simbol)[2]
    pe = Pf(*np.meshgrid(pusat, pusat, indexing="ij"), 1.0)
    e = np.array([max(np.abs(u - Uf(Xu, Yu, 1.0)).max(),
                      np.abs(v - Vf(Xv, Yv, 1.0)).max()),
                  np.abs(p - pe + pe.mean()).max()])
    o = np.log2(lama / e) if lama is not None else (np.nan,) * 2
    print(f"{N:4d}   {e[0]:.2e} {o[0]:5.2f}  {e[1]:.2e} {o[1]:5.2f}   "
          f"{np.abs(divergensi(u, v, h)).max():.0e}")
    lama = e

# 3. Rongga dengan tutup yang bergeser, Re = 100
def rongga(N, re, t_akhir):
    h = 1 / N
    sol = solve_ivp(f, (0, t_akhir), np.zeros(2 * N * N), rtol=1e-5,
                    atol=1e-7, t_eval=[0.9 * t_akhir, t_akhir],
                    args=(h, 1 / re, 1.0, simbol_neumann(N, h)))
    beda = np.abs(sol.y[:, 1] - sol.y[:, 0]).max()
    return (*sol.y[:, 1].reshape(2, N, N), beda)

def ekstrem(w, tanda):
    """Puncak parabola lewat tiga titik di sekitar maks tanda * w."""
    i = np.argmax(tanda * w[1:-1]) + 1
    a, b, c = w[i - 1:i + 2]
    return b - (c - a)**2 / (8 * (a - 2 * b + c))

ghia_y = np.array([0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813,
                   0.4531, 0.5, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609,
                   0.9688, 0.9766])
ghia_u = np.array([-0.03717, -0.04192, -0.04775, -0.06434, -0.10150,
                   -0.15662, -0.21090, -0.20581, -0.13641, 0.00332,
                   0.23151, 0.68717, 0.73722, 0.78871, 0.84123])
print("rongga Re = 100 pada garis tengah")
print("   N     min u     min v     maks v   selisih akhir")
hasil = []
for N in (16, 32, 64):
    u, v, beda = rongga(N, 100, 25.0)
    ut, vt = u[N // 2], v[:, N // 2]
    hasil.append([ekstrem(ut, -1), ekstrem(vt, -1), ekstrem(vt, 1)])
    print(f"{N:4d}  " + "  ".join(f"{q:8.5f}" for q in hasil[-1])
          + f"   {beda:.0e}")
r = np.array(hasil[2]) + (np.array(hasil[2]) - hasil[1]) / 3
print("extr  " + "  ".join(f"{q:8.5f}" for q in r))
print("Ghia  -0.21090  -0.24533   0.17527")
yp = np.r_[0, (np.arange(N) + 0.5) / N, 1]
s = np.interp(ghia_y, yp, np.r_[0, ut, 1]) - ghia_u
print(f"beda terbesar dari 15 angka Ghia: {np.abs(s).max():.4f} "
      f"di y = {ghia_y[np.abs(s).argmax()]}")

# Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 1.95),
                       width_ratios=(1.1, 1.25, 1))
h = 1 / N
c = (np.arange(N) + 0.5) * h
uc = 0.5 * (u + np.roll(u, -1, axis=0))
vc = 0.5 * (v + np.roll(v, -1, axis=1))
ax[0].streamplot(c, c, uc.T, vc.T, density=0.8, linewidth=0.5,
                 arrowsize=0.5, color="C0")
ax[0].set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xlabel="$x$",
          ylabel="$y$", xticks=[0, 1], yticks=[0, 1],
          title="garis aliran")
a, b = gaya(u, v, h, 0.01, 1.0)
p = proyeksi(a, b, h, simbol_neumann(N, h))[2]
im = ax[1].contourf(c, c, p.T, np.linspace(-0.15, 0.25, 17),
                    extend="both")
fig.colorbar(im, ax=ax[1], ticks=[-0.1, 0, 0.1, 0.2])
ax[1].set(aspect="equal", xlabel="$x$", xticks=[0, 1], yticks=[],
          title="tekanan")
ax[2].plot(np.r_[0, ut, 1], yp, label="$N=64$")
ax[2].plot(ghia_u, ghia_y, "ko", ms=2.5, mfc="w", mew=0.6, label="Ghia")
ax[2].set(xlabel="$u(0.5,y)$", yticks=[0, 1], title="garis tengah")
ax[2].legend(loc="lower right")
fig.savefig("../gambar/bab27_rongga.pdf")
