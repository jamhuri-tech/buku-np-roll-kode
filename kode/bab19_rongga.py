import numpy as np
from scipy import sparse
from scipy.fft import dstn, idstn
from scipy.sparse.linalg import (LinearOperator, cg, gmres, minres,
                                 spsolve)
import matplotlib.pyplot as plt

def geser_2d(u, s, axis, sisi, xs, ys, h):
    """np.roll(u, s, axis), lalu koreksi tepi yang datang dari batas.

    sisi: ("P", None) periodik; ("D", g) nilai u; ("N", p) turunan
    arah +x atau +y; ("R", (beta, u_inf)) dengan -u_n = beta (u -
    u_inf). g dan p: bilangan atau fungsi g(x, y). xs, ys: koordinat
    entri u. s = 1 tetangga minus (kiri, bawah), s = -1 tetangga plus.
    """
    v = np.roll(u, s, axis=axis)
    jenis, data = sisi
    if jenis == "P":
        return v
    tepi, cermin = (0, 1) if s == 1 else (-1, -2)
    w, u0 = np.moveaxis(v, axis, 0), np.moveaxis(u, axis, 0)
    c = (xs, ys)[axis]
    letak = c[tepi] - s * h if jenis == "D" else c[tepi]
    xb, yb = (letak, ys) if axis == 0 else (xs, letak)
    nilai = data(xb, yb) if callable(data) else data
    if jenis == "D":
        w[tepi] = nilai
    elif jenis == "N":
        w[tepi] = u0[cermin] - s * 2 * h * nilai
    else:
        beta, u_inf = data
        w[tepi] = u0[cermin] - 2 * h * beta * (u0[tepi] - u_inf)
    return v

def koreksi_batas_2d(u, x, y, bc):
    """Tetangga xm, xp, ym, yp dengan koreksi keempat sisi.

    bc = (kiri, kanan, bawah, atas); x, y: koordinat titik disimpan.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (geser_2d(u, 1, 0, bc[0], x, y, dx),
            geser_2d(u, -1, 0, bc[1], x, y, dx),
            geser_2d(u, 1, 1, bc[2], x, y, dy),
            geser_2d(u, -1, 1, bc[3], x, y, dy))

def lap5_bc(u, x, y, bc):
    """Laplacian 5 titik dengan kondisi batas bc."""
    xm, xp, ym, yp = koreksi_batas_2d(u, x, y, bc)
    dx, dy = x[1] - x[0], y[1] - y[0]
    return (xm - 2 * u + xp) / dx**2 + (ym - 2 * u + yp) / dy**2

def simbol(N):
    """Nilai eigen -lap5 dengan u = 0 di tepi kotak satuan."""
    lam = 4 * N**2 * np.sin(np.pi * np.arange(1, N) / (2 * N))**2
    return lam[:, None] + lam[None, :]

def helmholtz_dst(s, kap2, N):
    """Selesaikan -lap5 u - kap2 u = s, u = 0 di tepi."""
    return idstn(dstn(s, type=1) / (simbol(N) - kap2), type=1)

def operator(x, kap2, bc):
    """LinearOperator untuk -lap5 - kap2 dengan data batas nol."""
    n = x.size
    def matvec(v):
        u = v.reshape(n, n)
        return -(lap5_bc(u, x, x, bc) + kap2 * u).ravel()
    return LinearOperator((n * n, n * n), dtype=float, matvec=matvec)

def eksak(X, Y):
    """Solusi manufaktur, nol di tepi."""
    return X * (1 - X) * np.exp(X) * Y * (1 - Y)

def sumber(X, Y, kap2):
    """s = -lap u - kap2 u untuk solusi manufaktur."""
    p, q = X * (1 - X) * np.exp(X), Y * (1 - Y)
    return (3 * X + X**2) * np.exp(X) * q + 2 * p - kap2 * p * q

bc = (("D", 0.0),) * 4
N = 64
x = np.arange(1, N) / N
X, Y = np.meshgrid(x, x, indexing="ij")
T = sparse.diags([-1, 2, -1], [-1, 0, 1], shape=(N - 1, N - 1)) * N**2
I1 = sparse.identity(N - 1)
Lap = sparse.kron(T, I1) + sparse.kron(I1, T)
riwayat = {}
print("kap  negatif  metode      info  iterasi  puncak res  residu"
      "    |u-u_dst|")
rng = np.random.default_rng(1)
s = rng.standard_normal((N - 1, N - 1))
b, nb = s.ravel(), np.linalg.norm(s)
for kap in (2.0, 12.0, 30.0):
    A, ud = operator(x, kap**2, bc), helmholtz_dst(s, kap**2, N)
    neg = (simbol(N) < kap**2).sum()
    for nama, metode, opsi in (
            ("cg", cg, dict(rtol=1e-9)),
            ("minres", minres, dict(rtol=1e-13)),
            ("gmres(50)", gmres, dict(rtol=1e-9, restart=50,
                                      callback_type="x"))):
        rw = []
        maks = 40 if metode is gmres else 2000
        v, info = metode(A, b, maxiter=maks, callback=lambda
                         v: rw.append(np.linalg.norm(b - A @ v) / nb),
                         **opsi)
        res = np.linalg.norm(b - A @ v) / nb
        k = len(rw) * (50 if metode is gmres else 1)
        print(f"{kap:3.0f}  {neg:7d}  {nama:10s}  {info:4d}  {k:7d}"
              f"  {max(rw):10.1e}  {res:.0e}"
              f"  {np.abs(v - ud.ravel()).max():9.0e}")
        riwayat[kap, nama] = np.array(rw)
    v = spsolve((Lap - kap**2 * sparse.identity(b.size)).tocsc(), b)
    print(f"{kap:3.0f}  {neg:7d}  spsolve    {'':28s}"
          f"{np.linalg.norm(b - A @ v) / nb:.0e}"
          f"  {np.abs(v - ud.ravel()).max():9.0e}")

mode = lambda m, n, x: np.outer(np.sin(m * np.pi * x),
                             np.sin(n * np.pi * x)).ravel()
kap2 = (simbol(N)[0, 0] + simbol(N)[0, 1]) / 2
A, b = operator(x, kap2, bc), mode(1, 1, x) + mode(1, 2, x)
print(f"dua mode, kap = {np.sqrt(kap2):.4f}: b.Ab / |b||Ab| = "
      f"{b @ (A @ b) / np.linalg.norm(b) / np.linalg.norm(A @ b):.0e}")
for nama, metode, rtol in (("cg", cg, 1e-9), ("minres", minres, 1e-13)):
    v, info = metode(A, b, rtol=rtol, maxiter=2000)
    print(f"  {nama:6s}  info {info:4d}  residu "
          f"{np.linalg.norm(b - A @ v) / np.linalg.norm(b):.0e}")

print("galat solusi manufaktur:")
print("kap^2       N=16      N=32      N=64      N=128     N=256")
for kap2 in (4.0, 144.0, 98.0):
    e = []
    for N in (16, 32, 64, 128, 256):
        x = np.arange(1, N) / N
        X, Y = np.meshgrid(x, x, indexing="ij")
        u = helmholtz_dst(sumber(X, Y, kap2), kap2, N)
        e.append(np.abs(u - eksak(X, Y)).max())
    e = np.array(e)
    print(f"{kap2:5.0f}    " + "  ".join(f"{v:.2e}" for v in e))
    print("  orde             " + "  ".join(
        f"{v:8.2f}" for v in np.log2(e[:-1] / e[1:])))
lam13 = [simbol(N)[0, 2] for N in (16, 32, 64, 128, 256)]
print("lambda_13 diskret: " + "  ".join(f"{v:.3f}" for v in lam13)
      + f"   kontinu {10 * np.pi**2:.3f}")

N = 128
x = np.arange(1, N) / N
X, Y = np.meshgrid(x, x, indexing="ij")
s = np.exp(-((X - 0.3)**2 + (Y - 0.4)**2) / (2 * 0.03**2))
kap = np.linspace(2, 20, 1801)
sh = dstn(s, type=1, norm="ortho")
lam = simbol(N)
respons = [np.sqrt((np.abs(sh / (lam - k**2 * (1 + 1j * eta)))**2).sum())
           / N for eta in (0, 0.02) for k in kap]
respons = np.reshape(respons, (2, -1))
puncak = (respons[1, 1:-1] > respons[1, :-2]) \
    & (respons[1, 1:-1] > respons[1, 2:])
puncak &= kap[1:-1] < 14.5
print("puncak kurva teredam:", np.round(kap[1:-1][puncak], 2))
mn = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (1, 4), (3, 3), (2, 4)]
print("pi sqrt(m^2 + n^2):  ",
      np.array([round(np.pi * np.hypot(*p), 2) for p in mn]))

fig = plt.figure(figsize=(4.843, 3.7))
atas, bawah = fig.subfigures(2, 1, height_ratios=[1.15, 1])
ax, kanan = atas.subplots(1, 2)
ax.semilogy(kap, respons[0], c="0.6", lw=0.6, label=r"$\eta=0$")
ax.semilogy(kap, respons[1], c="C3", label=r"$\eta=0.02$")
ax.set(xlabel=r"$\kappa$", ylabel=r"$\|u\|$", xlim=(2, 20),
       ylim=(1e-4, 30))
ax.legend(loc="upper right", ncol=2, fontsize=7)
for nama in ("cg", "minres"):
    kanan.semilogy(riwayat[30.0, nama], lw=0.7, label=nama)
kanan.set(xlabel="iterasi", ylabel="residu relatif")
kanan.legend()
axs = bawah.subplots(1, 3)
for ax, k in zip(axs, (8.9, 10.0, 17.0)):
    u = helmholtz_dst(s, k**2, N)
    b_maks = np.abs(u).max()
    ax.pcolormesh(X, Y, u, cmap="RdBu_r", vmin=-b_maks, vmax=b_maks,
                  shading="nearest", rasterized=True)
    ax.plot(0.3, 0.4, "k+", ms=4)
    ax.set(aspect="equal", xticks=[], yticks=[],
           title=rf"$\kappa={k}$")
fig.savefig("../gambar/bab19_rongga.pdf")
