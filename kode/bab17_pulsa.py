import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.special import dawsn, j0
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

def f(t, y, shape, x, y_grid, bc, c):
    """u_t = v, v_t = c^2 lap u; y = [u, v] (vektor blok)."""
    u, v = y.reshape(2, *shape)
    return np.concatenate([v.ravel(),
                           c**2 * lap5_bc(u, x, y_grid, bc).ravel()])

def radial(t, c, s0, r_maks):
    """u(r, t) dari integral Hankel, sebagai fungsi spline dalam r."""
    r = np.linspace(0, r_maks, 1201)
    kap = np.linspace(0, 9 / s0, 1201)
    bobot = np.full(kap.size, kap[1])
    bobot[[0, -1]] *= 0.5                      # aturan trapesium
    amp = s0**2 * kap * np.exp(-0.5 * (s0 * kap)**2)
    inti = amp * np.cos(c * kap * t) * bobot
    return CubicSpline(r, j0(np.outer(r, kap)) @ inti)

def bayangan(X, Y, t, c, s0, x0, y0):
    """Jumlah pulsa asli dan tiga bayangannya di balik x=0 dan y=0."""
    u = radial(t, c, s0, 7.5)
    return sum(u(np.hypot(X - sx * x0, Y - sy * y0))
               for sx in (1, -1) for sy in (1, -1))

L, c, s0, x0, y0 = 4.0, 1.0, 0.12, 1.0, 1.0
bc = (("N", 0.0),) * 4
opsi = dict(method="DOP853", rtol=1e-7, atol=1e-9)
t_simpan = [0.5, 1.0, 1.5, 2.2]
print("pulsa di dekat pojok, batas Neumann: galat maksimum")
print("   N   t=0.5      t=1.0      t=1.5      t=2.2     orde  nfev")
lama = None
for N in (40, 80, 160, 320):
    h = L / N
    x = np.arange(N + 1) * h                   # titik batas disimpan
    X, Y = np.meshgrid(x, x, indexing="ij")
    u0 = np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * s0**2))
    sol = solve_ivp(f, (0, t_simpan[-1]),
                    np.concatenate([u0.ravel(), 0 * u0.ravel()]),
                    t_eval=t_simpan, args=(X.shape, x, x, bc, c),
                    **opsi)
    u = sol.y[:u0.size].T.reshape(-1, *X.shape)
    e = [np.abs(uj - bayangan(X, Y, t, c, s0, x0, y0)).max()
         for uj, t in zip(u, t_simpan)]
    orde = f"{np.log2(lama / e[-1]):.2f}" if lama else "  - "
    lama = e[-1]
    print(f"  {N:3d}  " + "  ".join(f"{v:.3e}" for v in e)
          + f"  {orde}  {sol.nfev:5d}")

# Ekor gelombang 2D di titik pusat pulsa (N = 320)
tt = np.linspace(0, 1.5, 76)
sol = solve_ivp(f, (0, tt[-1]),
                np.concatenate([u0.ravel(), 0 * u0.ravel()]),
                t_eval=tt, args=(X.shape, x, x, bc, c), **opsi)
j = np.ravel_multi_index((round(x0 / h), round(y0 / h)), X.shape)
pusat = sol.y[j]
z = c * tt / (np.sqrt(2) * s0)
eksak = 1 - 2 * z * dawsn(z)
print("simpangan di pusat pulsa: hitung, eksak, dan ekor -(s0/ct)^2")
for m in (10, 30, 50, 70):
    print(f"  t = {tt[m]:.1f}: {pusat[m]:9.6f}  {eksak[m]:9.6f}  "
          f"{-(s0 / (c * tt[m]))**2:9.6f}")

# Gelombang bidang periodik dengan |kappa| sama, arah berbeda
def laju_fase(p, q, N, c):
    """c_h dari satu mode exp(i(px + qy)) di [0, 2 pi)^2."""
    h = 2 * np.pi / N
    x = np.arange(N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    e = np.exp(1j * (p * X + q * Y))
    kap = np.hypot(p, q)
    wh = 2 * c / h * np.hypot(np.sin(p * h / 2), np.sin(q * h / 2))
    y0 = np.concatenate([e.ravel(), -1j * wh * e.ravel()])
    sol = solve_ivp(f, (0, 1.0), y0, t_eval=[1.0], method="DOP853",
                    rtol=1e-10, atol=1e-12,
                    args=(X.shape, x, x, (("P", None),) * 4, c))
    proyeksi = np.vdot(e, sol.y[:N * N, -1].reshape(X.shape)) / N**2
    putaran = 2 * np.pi * np.round((wh - c * kap) / (2 * np.pi))
    selisih = np.angle(proyeksi * np.exp(1j * c * kap)) - putaran
    return 1 - selisih / (c * kap), wh / (c * kap), kap * h

print("laju fase c_h/c pada |kappa| = 5: arah sumbu dan arah (4, 3)")
print("   N  kappa h   (5,0): ukur  rumus     (4,3): ukur  rumus")
for N in (20, 40, 80):
    r1, r2 = laju_fase(5, 0, N, c), laju_fase(4, 3, N, c)
    print(f"  {N:2d}   {r1[2]:.4f}    {r1[0]:.6f}  {r1[1]:.6f}    "
          f"{r2[0]:.6f}  {r2[1]:.6f}")

fig, axs = plt.subplots(2, 3, figsize=(4.843, 3.35))
for ax, uj, t in zip(axs.flat, u, t_simpan):
    pc = ax.pcolormesh(X, Y, uj, cmap="RdBu_r", vmin=-0.25,
                       vmax=0.25, shading="gouraud", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([0, 2, 4])
    ax.set_yticks([0, 2, 4])
    ax.set_title(f"$t={t:g}$")
fig.colorbar(pc, ax=axs, shrink=0.6, pad=0.02, location="left")
ax = axs[1, 1]
ax.plot(tt, eksak, "0.6", lw=2, label="eksak")
ax.plot(tt, pusat, "k--", lw=0.8, label="$N=320$")
ax.axhline(0, color="0.8", lw=0.5, zorder=0)
ax.set(xlabel="$t$", ylim=(-0.4, 1.05), title="$u$ di pusat")
ax.legend(fontsize=6)
ax = axs[1, 2]
th = np.linspace(0, np.pi / 2, 91)
for kh, warna in ((0.5, "C0"), (1.0, "C1"), (1.5, "C3")):
    rasio = 2 / kh * np.hypot(np.sin(kh * np.cos(th) / 2),
                              np.sin(kh * np.sin(th) / 2))
    ax.plot(np.degrees(th), rasio, color=warna, lw=0.9,
            label=rf"$\kappa h={kh:g}$")
ax.set(xlabel=r"$\theta$ (derajat)", title="$c_h/c$", ylim=(0.86, 1),
       xticks=[0, 45, 90])
ax.legend(fontsize=6, loc="lower center", labelspacing=0.2)
fig.savefig("../gambar/bab17_pulsa.pdf")
