import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp, cumulative_simpson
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

def matriks_geser(kol):
    """Matriks sparse G: (G @ v)[r] = v[kol.flat[r]]; kol < 0 -> 0."""
    k = np.ravel(kol)
    r = np.arange(k.size)
    sah = k >= 0
    return sparse.csr_matrix((np.ones(sah.sum()), (r[sah], k[sah])),
                             shape=(k.size, k.size))

def pola_roll(shape, geseran, periodik=True):
    """jac_sparsity dari daftar geseran (s, axis) np.roll di dalam f."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    J = sparse.identity(idx.size, format="csr")
    for s, axis in geseran:
        kol = np.roll(idx, s, axis=axis)
        if not periodik:
            asal = np.indices(shape)[axis] - s
            kol[(asal < 0) | (asal >= shape[axis])] = -1
        J = J + matriks_geser(kol)
    J.data[:] = 1.0
    return J

def f(t, v, shape, x, y, bc, eps):
    """Allen-Cahn: u_t = eps^2 lap u + u - u^3."""
    u = v.reshape(shape)
    return (eps**2 * lap5_bc(u, x, y, bc) + u - u**3).ravel()

def jari(u, h):
    """Jari-jari dari luas daerah u > 0: luas = integral (1 + u)/2."""
    w = np.ones(u.shape[0])
    w[[0, -1]] = 0.5                              # bobot trapesium
    luas = h**2 * w @ ((1 + u) / 2) @ w
    return np.sqrt(luas / np.pi)

def energi(u, h, eps):
    """Energi diskret periodik e_h dengan beda maju."""
    ux = (np.roll(u, -1, axis=0) - u) / h
    uy = (np.roll(u, -1, axis=1) - u) / h
    return h**2 * np.sum(eps**2 / 2 * (ux**2 + uy**2)
                         + (1 - u**2)**2 / 4)

eps, r0, N = 0.02, 0.3, 128
h = 1.0 / N
x = y = np.arange(N + 1) * h              # Neumann: batas disimpan
X, Y = np.meshgrid(x, y, indexing="ij")
bc = (("N", 0.0),) * 4
r = np.hypot(X - 0.5, Y - 0.5)
u0 = np.tanh((r0 - r) / (np.sqrt(2) * eps))       # lingkaran u = +1
t_mati = r0**2 / (2 * eps**2)
print(f"ramalan: r^2 = r0^2 - 2 eps^2 t, lenyap pada t = {t_mati:.1f}")
tt = np.linspace(0, 100, 51)
geseran = [(1, 0), (-1, 0), (1, 1), (-1, 1)]
for metode in ["RK45", "BDF"]:
    kw = {}
    if metode == "BDF":
        kw["jac_sparsity"] = pola_roll(X.shape, geseran, False)
    s = solve_ivp(f, (0, tt[-1]), u0.ravel(), method=metode,
                  t_eval=tt, rtol=1e-6, atol=1e-8,
                  args=(X.shape, x, y, bc, eps), **kw)
    print(f"{metode}: nfev {s.nfev}, njev {s.njev}, nlu {s.nlu}")
U = s.y.T.reshape(-1, N + 1, N + 1)
rr = np.array([jari(u, h) for u in U])
sel = (tt >= 10) & (tt <= 90)
kemiringan = np.polyfit(tt[sel], rr[sel]**2, 1)[0]
print(f"d(r^2)/dt: terukur {kemiringan:.4e}, ramalan "
      f"{-2 * eps**2:.4e}, rasio {kemiringan / (-2 * eps**2):.4f}")
for j in [0, 10, 25, 50]:
    print(f"  t = {tt[j]:5.1f}: r = {rr[j]:.5f}, ramalan "
          f"{np.sqrt(r0**2 - 2 * eps**2 * tt[j]):.5f}")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.0),
                        width_ratios=[1, 1.3])
th = np.linspace(0, 2 * np.pi, 100)
for j, warna in [(0, "C0"), (25, "C1"), (50, "C2")]:
    axs[0].contour(X, Y, U[j], [0.0], colors=warna, linewidths=0.8)
    rj = np.sqrt(r0**2 - 2 * eps**2 * tt[j])
    axs[0].plot(0.5 + rj * np.cos(th), 0.5 + rj * np.sin(th), "k:",
                lw=0.8)
    axs[0].text(0.5, 0.5 + rj - 0.06, f"$t={tt[j]:g}$", ha="center",
                fontsize=6)
axs[0].set_aspect("equal")
axs[0].set_xlim(0, 1)
axs[0].set_ylim(0, 1)
axs[0].set_title("garis $u=0$ dan ramalan (titik)")
axs[1].plot(tt, rr**2, "k-", lw=0.8, label="terukur")
axs[1].plot(tt, r0**2 - 2 * eps**2 * tt, "C1--", lw=0.8,
            label=r"$r_0^2-2\varepsilon^2t$")
axs[1].set_xlabel("$t$")
axs[1].set_ylabel("$r^2$")
axs[1].legend(fontsize=6.5)
fig.savefig("../gambar/bab16_allen_cahn.pdf")

x = y = np.arange(N) * h                          # periodik
X, Y = np.meshgrid(x, y, indexing="ij")
bc = (("P", None),) * 4
u0 = 0.1 * np.random.default_rng(16).standard_normal(X.shape)
tt = np.linspace(0, 40, 401)
s = solve_ivp(f, (0, tt[-1]), u0.ravel(), method="BDF", t_eval=tt,
              rtol=1e-7, atol=1e-9, args=(X.shape, x, y, bc, eps),
              jac_sparsity=pola_roll(X.shape, geseran))
print(f"pemisahan fase: nfev {s.nfev}, njev {s.njev}, nlu {s.nlu}")
U = s.y.T.reshape(-1, N, N)
e = np.array([energi(u, h, eps) for u in U])
laju = np.array([h**2 * np.sum(f(0, u.ravel(), X.shape, x, y, bc,
                                  eps)**2) for u in U])
j1 = 10                                           # mulai t = 1
hilang = cumulative_simpson(laju[j1:], x=tt[j1:], initial=0)
print(f"energi turun monoton: {bool(np.all(np.diff(e) < 0))}")
print(f"maks |e_h(t) - e_h(1) + integral h^2 sum f^2| = "
      f"{np.abs(e[j1:] - e[j1] + hilang).max():.2e}")
for j in [0, 10, 30, 60, 150, 400]:
    print(f"  t = {tt[j]:4.0f}: e_h = {e[j]:.5f}, rata-rata u = "
          f"{U[j].mean():+.4f}")

fig = plt.figure(figsize=(4.843, 2.1))
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.6])
for k, j in enumerate([30, 60, 150, 400]):
    ax = fig.add_subplot(gs[k])
    ax.pcolormesh(X, Y, U[j], cmap="RdBu_r", vmin=-1, vmax=1,
                  shading="nearest", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"$t={tt[j]:g}$")
ax = fig.add_subplot(gs[4])
ax.loglog(tt[1:], e[1:], "k-", lw=0.8)
ax.set_xlabel("$t$")
ax.set_title("$e_h(t)$")
fig.savefig("../gambar/bab16_pemisahan.pdf")
