import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def minmod(a, b):
    """Limiter minmod: kemiringan terkecil jika tandanya sama."""
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a),
                                                        np.abs(b))

def fluks_air(w, axis, g):
    """Flux air dangkal arah axis; w = [h, m, n], m = h u, n = h v."""
    kec = w[1 + axis] / w[0]
    q = kec * w                        # [h u_n, m u_n, n u_n]
    q[1 + axis] += 0.5 * g * w[0]**2
    return q, np.abs(kec) + np.sqrt(g * w[0])

def rusanov(wl, wr, axis, g):
    """Flux Rusanov: alpha = max(|u_n| + sqrt(g h)) di sisi sel."""
    ql, al = fluks_air(wl, axis, g)
    qr, ar = fluks_air(wr, axis, g)
    return 0.5 * (ql + qr) - 0.5 * np.maximum(al, ar) * (wr - wl)

def tetangga(w, s, axis, tepi, dinding):
    """np.roll sepanjang axis, lalu sel bayangan diisi dari `tepi`.

    Transmissive: salin sel tepi. Dinding: salin sel tepi dan balik
    tanda momentum yang tegak lurus dinding.
    """
    v = np.roll(w, s, axis=axis + 1)
    j = 0 if s == 1 else -1
    a, b = np.moveaxis(v, axis + 1, 1), np.moveaxis(tepi, axis + 1, 1)
    a[:, j] = b[:, j]
    if dinding:
        a[1 + axis, j] *= -1
    return v

def beda_fluks(w, axis, dx, g, dinding):
    """(q_{i+1/2} - q_{i-1/2}) / h sepanjang axis, MUSCL minmod."""
    wm = tetangga(w, 1, axis, w, dinding)
    wp = tetangga(w, -1, axis, w, dinding)
    s = minmod(w - wm, wp - w)
    kiri, kanan = w - 0.5 * s, w + 0.5 * s     # nilai di sisi sel i
    qp = rusanov(kanan, tetangga(kiri, -1, axis, kanan, dinding),
                 axis, g)
    qm = rusanov(tetangga(kanan, 1, axis, kiri, dinding), kiri,
                 axis, g)
    return (qp - qm) / dx

def f(t, y, shape, dx, g, dinding):
    """Air dangkal 2D konservatif; w = [h, m, n]."""
    w = y.reshape(3, *shape)
    return -(beda_fluks(w, 0, dx, g, dinding)
             + beda_fluks(w, 1, dx, g, dinding)).ravel()

def f_radial(t, y, r, dr, g):
    """Air dangkal radial: suku geometri -[m, m^2/h] / r."""
    w = y.reshape(3, -1, 1)                    # n = 0 (tanpa putaran)
    s = w * w[1] / w[0]
    s[2] = 0.0
    return -(beda_fluks(w, 0, dr, g, True) + s / r[:, None]).ravel()

def jalankan(N, L, awal, t_eval, dinding, g):
    """Sel persegi [-L/2, L/2]^2; air mula-mula diam."""
    dx = L / N
    x = (np.arange(N) + 0.5) * dx - L / 2
    X, Y = np.meshgrid(x, x, indexing="ij")
    w0 = np.zeros((3, N, N))
    w0[0] = awal(X, Y)
    sol = solve_ivp(f, (0, t_eval[-1]), w0.ravel(), t_eval=t_eval,
                    args=((N, N), dx, g, dinding), **opsi)
    return X, Y, dx, w0, sol.y.T.reshape(-1, 3, N, N), sol.nfev

g, L, r0, h1, h2 = 9.81, 40.0, 5.0, 2.0, 1.0
opsi = dict(method="RK45", rtol=1e-5, atol=1e-8)
bendungan = lambda X, Y: np.where(X**2 + Y**2 < r0**2, h1, h2)
t_eval = [0.5, 1.0, 2.0]

n_r = 2000                                     # acuan radial 1D
dr = 20.0 / n_r
r = (np.arange(n_r) + 0.5) * dr
w0 = np.zeros((3, n_r))
w0[0] = np.where(r < r0, h1, h2)
acuan = solve_ivp(f_radial, (0, 2.0), w0.ravel(), t_eval=t_eval,
                  args=(r, dr, g), **opsi)
h_acuan = acuan.y[:n_r].T

print("bendungan lingkaran, t = 2: banding acuan radial, simetri")
print("   N   L1(h)      orde  dmassa    |h - h^T|  |h - balik x|"
      "  nfev")
lama, simpan = None, {}
for N in (50, 100, 200):
    X, Y, dx, w0, w, nfev = jalankan(N, L, bendungan, t_eval, False,
                                     g)
    u = w[-1, 0]
    e = dx**2 * np.abs(u - np.interp(np.hypot(X, Y), r,
                                    h_acuan[-1])).sum()
    orde = f"{np.log2(lama / e):.2f}" if lama else "  - "
    lama = e
    simpan[N] = (X, Y, w)
    print(f"  {N:3d}  {e:.3e}  {orde}  "
          f"{dx**2 * (u.sum() - w0[0].sum()):8.1e}   "
          f"{np.abs(u - u.T).max():.1e}    "
          f"{np.abs(u - u[::-1]).max():.1e}      {nfev:5d}")

# Kolam tertutup: kolom air di pojok, empat dinding pantul
kolom = lambda X, Y: 1 + np.exp(-((X + 3)**2 + (Y + 2)**2) / 2)
t_kolam = [0.0, 1.0, 2.0, 4.0]
Xk, Yk, dxk, wk0, wk, nfev = jalankan(100, 10.0, kolom, t_kolam,
                                     True, g)
print("kolam tertutup 10 m x 10 m, N = 100: massa dan energi")
for t, w in zip(t_kolam, wk):
    e = 0.5 * (w[1]**2 + w[2]**2) / w[0] + 0.5 * g * w[0]**2
    print(f"  t = {t:g}: dmassa {dxk**2 * (w[0] - wk0[0]).sum():8.1e}, "
          f"energi {dxk**2 * e.sum():.4f}, max h {w[0].max():.4f}")

fig, axs = plt.subplots(2, 3, figsize=(4.843, 3.4))
X, Y, w = simpan[200]
for ax, j in zip(axs[0], (0, 2)):
    pc = ax.pcolormesh(X, Y, w[j, 0], cmap="viridis", vmin=0.7,
                       vmax=2, shading="nearest", rasterized=True)
    ax.set(title=f"$t={t_eval[j]:g}$ s", aspect="equal",
           xticks=[-15, 0, 15], yticks=[-15, 0, 15])
fig.colorbar(pc, ax=axs[0, :2], shrink=0.8, pad=0.02)
ax = axs[0, 2]
ax.plot(r, h_acuan[-1], "k-", lw=0.7, label="acuan radial")
d = np.arange(100, 200)
ax.plot(X[d, 100], w[-1, 0][d, 100], "C0.", ms=2, label="sumbu $x$")
ax.plot(np.sqrt(2) * X[d, 0], w[-1, 0][d, d], "C3.", ms=2,
        label="diagonal")
ax.set(xlim=(0, 16), xlabel="$r$ (m)", title="$h$ (m), $t=2$ s",
       ylim=(0.6, 1.75))
ax.legend(fontsize=6, handlelength=1)
for ax, t, w in zip(axs[1], t_kolam[1:], wk[1:]):
    pc = ax.pcolormesh(Xk, Yk, w[0], cmap="viridis", vmin=0.85,
                       vmax=1.4, shading="nearest", rasterized=True)
    ax.set(title=f"kolam, $t={t:g}$ s", aspect="equal",
           xticks=[-4, 0, 4], yticks=[-4, 0, 4])
fig.colorbar(pc, ax=axs[1], shrink=0.8, pad=0.02)
fig.savefig("../gambar/bab17_airdangkal.pdf")
