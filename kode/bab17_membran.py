import numpy as np
from scipy.integrate import solve_ivp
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

def omega(m, n, c):
    """Frekuensi sudut mode (m, n) membran satuan."""
    return c * np.pi * np.hypot(m, n)

def omega_h(m, n, c, h):
    """Frekuensi sudut mode (m, n) untuk Laplacian lima titik."""
    return 2 * c / h * np.hypot(np.sin(m * np.pi * h / 2),
                                np.sin(n * np.pi * h / 2))

def energi(u, v, h, c):
    """Energi diskret membran; tepi u = 0 ditambahkan dengan np.pad."""
    p = np.pad(u, 1)
    dx, dy = np.diff(p, axis=0) / h, np.diff(p, axis=1) / h
    return h**2 * (0.5 * np.sum(v**2)
                   + 0.5 * c**2 * (np.sum(dx**2) + np.sum(dy**2)))

def grid(N):
    """Titik dalam x_i = i h, i = 1..N-1."""
    x = np.arange(1, N) / N
    return x, *np.meshgrid(x, x, indexing="ij"), 1.0 / N

def mode(m, n, X, Y):
    return np.sin(m * np.pi * X) * np.sin(n * np.pi * Y)

c, bc = 1.0, (("D", 0.0),) * 4
opsi = dict(method="DOP853", rtol=1e-10, atol=1e-12)
t_akhir = 1.3
print("mode (m, n), t = 1.3: galat maksimum, frekuensi, energi")
print("  mode    N   galat PDP   orde  galat PDB   omega_h   "
      "omega     de_h/e_h")
for m, n in ((1, 1), (2, 1), (3, 2)):
    lama = None
    for N in (16, 32, 64, 128):
        x, X, Y, h = grid(N)
        p = mode(m, n, X, Y)
        y0 = np.concatenate([p.ravel(), 0 * p.ravel()])
        sol = solve_ivp(f, (0, t_akhir), y0, t_eval=[t_akhir],
                        args=(X.shape, x, x, bc, c), **opsi)
        u, v = sol.y[:, -1].reshape(2, *X.shape)
        w, wh = omega(m, n, c), omega_h(m, n, c, h)
        e = np.abs(u - p * np.cos(w * t_akhir)).max()
        eh = np.abs(u - p * np.cos(wh * t_akhir)).max()
        e0 = energi(p, 0 * p, h, c)
        orde = f"{np.log2(lama / e):.2f}" if lama else "  - "
        lama = e
        print(f"  ({m},{n})  {N:3d}   {e:.3e}  {orde}  {eh:.1e}   "
              f"{wh:8.5f}  {w:8.5f}  "
              f"{abs(energi(u, v, h, c) / e0 - 1):.0e}")

# Membran dipukul di satu titik: spektrum simpangan di titik lain
N, t_rekam, n_t = 40, 40.0, 4096
x, X, Y, h = grid(N)
v0 = np.exp(-((X - 0.3)**2 + (Y - 0.4)**2) / (2 * 0.06**2))
tt = np.arange(n_t) * t_rekam / n_t
sol = solve_ivp(f, (0, t_rekam), np.concatenate([0 * v0.ravel(),
                                                 v0.ravel()]),
                method="DOP853", rtol=1e-8, atol=1e-10, t_eval=tt,
                args=(X.shape, x, x, bc, c))
i, k = int(0.7 * N) - 1, int(0.6 * N) - 1      # titik (0.7, 0.6)
sinyal = sol.y[i * (N - 1) + k]
spektrum = np.abs(np.fft.rfft(sinyal * np.hanning(n_t), 8 * n_t))
w_fft = 2 * np.pi * np.fft.rfftfreq(8 * n_t, t_rekam / n_t)
print("membran dipukul, N = 40: puncak spektrum dekat omega_h")
print("  mode    omega_h   puncak    omega_h/omega_h(1,1)")
for m, n in ((1, 1), (2, 1), (2, 2), (3, 1)):
    wh = omega_h(m, n, c, h)
    dekat = np.abs(w_fft - wh) < 0.35
    puncak = w_fft[dekat][np.argmax(spektrum[dekat])]
    print(f"  ({m},{n})  {wh:8.4f}  {puncak:8.4f}  "
          f"{wh / omega_h(1, 1, c, h):8.4f}")

# Tiga mode berfrekuensi sama di PDP: m^2 + n^2 = 50
N = 40
x, X, Y, h = grid(N)
w17, w55 = omega_h(1, 7, c, h), omega_h(5, 5, c, h)
t_lepas = np.pi / abs(w17 - w55)
u0 = mode(1, 7, X, Y) + mode(5, 5, X, Y)
sol = solve_ivp(f, (0, t_lepas), np.concatenate([u0.ravel(),
                                                 0 * u0.ravel()]),
                t_eval=[t_lepas], args=(X.shape, x, x, bc, c), **opsi)
u = sol.y[:u0.size, -1].reshape(X.shape)
a17, a55 = (4 * h**2 * np.sum(u * mode(m, n, X, Y))
            for m, n in ((1, 7), (5, 5)))
print("mode (1,7) dan (5,5): omega sama, omega_h berbeda (N = 40)")
print(f"  omega = {omega(1, 7, c):.5f}, omega_h = {w17:.5f} dan "
      f"{w55:.5f}")
print(f"  t = pi/|selisih| = {t_lepas:.4f}: amplitudo {a17:.4f} dan "
      f"{a55:.4f}")

fig = plt.figure(figsize=(4.843, 3.1))
atas, bawah = fig.subfigures(2, 1, height_ratios=[1, 1])
xx = np.linspace(0, 1, 161)
XX, YY = np.meshgrid(xx, xx, indexing="ij")
for ax, alfa in zip(atas.subplots(1, 4), (0, 25, 45, 135)):
    al = np.radians(alfa)
    p = (np.cos(al) * mode(1, 2, XX, YY)
         + np.sin(al) * mode(2, 1, XX, YY))
    ax.pcolormesh(XX, YY, p, cmap="RdBu_r", vmin=-1.4, vmax=1.4,
                  shading="gouraud", rasterized=True)
    ax.contour(XX, YY, p, [0.0], colors="k", linewidths=0.9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(rf"$\alpha={alfa}^\circ$")
ax = bawah.subplots()
ax.semilogy(w_fft, spektrum / spektrum.max(), "k-", lw=0.7)
for m in range(1, 5):
    for n in range(1, m + 1):
        wh = omega_h(m, n, c, h)
        if wh < 12:
            ax.axvline(wh, color="C3", lw=0.5, ls="--")
            ax.text(wh, 1.8, f"$({m},{n})$", ha="center",
                    va="bottom", fontsize=7)
ax.set(xlim=(2, 12), ylim=(1e-5, 1.5), xlabel=r"$\omega$",
       ylabel="spektrum")
fig.savefig("../gambar/bab17_membran.pdf")
