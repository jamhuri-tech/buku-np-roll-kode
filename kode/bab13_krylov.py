import warnings
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, gmres, spsolve
import matplotlib.pyplot as plt

def operator(u, dx, km, kp, g0, gL):
    """a(u) = -(k u_x)_x dengan data Dirichlet g0, gL (afin)."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = g0
    up[-1] = gL
    q_kiri = -km * (u - um) / dx
    q_kanan = -kp * (up - u) / dx
    return (q_kanan - q_kiri) / dx

def buat_operator(dx, km, kp):
    """LinearOperator A u = a(u) dengan data batas nol (linear)."""
    n = km.size
    return LinearOperator((n, n), dtype=float,
                          matvec=lambda v: operator(v, dx, km, kp, 0, 0))

def prakondisi(dx, km, kp):
    """Prakondisi Jacobi M = D^{-1}, D = diagonal A."""
    d = (km + kp) / dx**2
    return LinearOperator((d.size, d.size), dtype=float,
                          matvec=lambda r: r / d)

def selesaikan(metode, A, b, **opsi):
    """Panggil cg/gmres; kembalikan solusi, info, dan riwayat residu."""
    riwayat = []
    if metode is cg:
        nb = np.linalg.norm(b)
        cb = lambda xk: riwayat.append(np.linalg.norm(b - A @ xk) / nb)
    else:
        cb = riwayat.append
        opsi["callback_type"] = "pr_norm"
    u, info = metode(A, b, rtol=1e-10, callback=cb, **opsi)
    return u, info, np.array(riwayat)

def eksak(x):
    """Solusi manufaktur u = sin(pi x) + x."""
    return np.sin(np.pi * x) + x

def sumber(x, c):
    """s = -(k u')' untuk k = exp(c x) dan u = sin(pi x) + x."""
    return -np.exp(c * x) * (c * (np.pi * np.cos(np.pi * x) + 1)
                             - np.pi**2 * np.sin(np.pi * x))

def tanda(rw, info):
    """Banyak iterasi; tanda * jika tidak konvergen (info > 0)."""
    return f"{rw.size}" + ("*" if info > 0 else "")

L, c, g0, gL = 1.0, 6.0, 0.0, 1.0
print("   N    cg  cg+M  gmres  gmres(20)  |cg - spsolve|  galat")
riwayat = {}
for N in (100, 200, 400, 800):
    dx = L / N
    x = np.arange(1, N) * dx
    km, kp = np.exp(c * (x - dx / 2)), np.exp(c * (x + dx / 2))
    A = buat_operator(dx, km, kp)
    b = sumber(x, c) - operator(np.zeros(N - 1), dx, km, kp, g0, gL)
    M = prakondisi(dx, km, kp)
    u1, i1, r1 = selesaikan(cg, A, b, maxiter=10 * N)
    u2, i2, r2 = selesaikan(cg, A, b, M=M, maxiter=10 * N)
    u3, i3, r3 = selesaikan(gmres, A, b, restart=N, maxiter=10)
    u4, i4, r4 = selesaikan(gmres, A, b, restart=20, maxiter=100)
    Am = sparse.diags([-km[1:], km + kp, -kp[:-1]], [-1, 0, 1]) / dx**2
    us = spsolve(Am.tocsc(), b)
    print(f"{N:4d}  {tanda(r1, i1):>4s}  {tanda(r2, i2):>4s}  "
          f"{tanda(r3, i3):>5s}  {tanda(r4, i4):>9s}   "
          f"{np.abs(u2 - us).max():.1e}        "
          f"{np.abs(us - eksak(x)).max():.2e}")
    riwayat[N] = (r1, r2, r3, r4)
v = np.random.default_rng(1).standard_normal(N - 1)
beda = np.abs(A @ v - Am @ v).max() / np.abs(Am @ v).max()
print(f"periksa matvec: |A v - A_m v| / |A_m v| = {beda:.1e}")

def neumann(u, dx):
    """a(u) = -u_xx grid sel, batas terisolasi (cermin)."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = u[0]
    up[-1] = u[-1]
    return -(um - 2 * u + up) / dx**2

N = 200
dx = L / N
x = (np.arange(N) + 0.5) * dx
An = LinearOperator((N, N), matvec=lambda v: neumann(v, dx), dtype=float)
ue = x**2 * (1 - x)**2                   # u_x = 0 di kedua ujung
ue = ue - ue.mean()
s = -2 + 12 * x - 12 * x**2              # s = -u''
print(f"Neumann murni, N = {N}: dx * jumlah s = {dx * s.sum():.2e}")
for nama, sk in (("langsung", s), ("tak cocok", s + 0.5),
                 ("diproyeksi", s - s.mean())):
    u, info, rw = selesaikan(cg, An, sk, maxiter=2 * N)
    u = u - u.mean()
    rel = np.linalg.norm(sk - An @ u) / np.linalg.norm(sk)
    print(f"  {nama:10s}: info {info:3d}, iterasi {rw.size:3d}, "
          f"residu {rel:.1e}, galat {np.abs(u - ue).max():.1e}")
    riwayat[nama] = rw
Anm = sparse.diags([-1, 2, -1], [-1, 0, 1], shape=(N, N)).tolil()
Anm[0, 0] = Anm[-1, -1] = 1
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    us = spsolve(Anm.tocsc() / dx**2, s - s.mean())
print(f"  spsolve: {w[0].category.__name__}, "
      f"semua hingga: {np.isfinite(us).all()}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
for r, nama, g in zip(riwayat[400], ("cg", "cg + Jacobi", "gmres",
                                     "gmres(20)"), ("-", "-", "--", "-")):
    axs[0].semilogy(r, g, label=nama)
axs[0].set(xlabel="iterasi", ylabel="residu relatif", ylim=(1e-11, 10))
axs[0].legend()
for nama, g in (("langsung", "-"), ("tak cocok", "-"),
                ("diproyeksi", "--")):
    axs[1].semilogy(riwayat[nama], g, label=nama)
axs[1].set(xlabel="iterasi", ylim=(1e-13, 1e19))
axs[1].legend()
fig.savefig("../gambar/bab13_krylov.pdf")
