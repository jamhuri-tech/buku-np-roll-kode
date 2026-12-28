import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.fft import dctn
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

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

def f(t, w, shape, x, y, bc, a, b, eps, d):
    """Schnakenberg: w = [ravel(u), ravel(v)]."""
    u, v = w.reshape((2,) + shape)
    r = u**2 * v
    fu = eps * lap5_bc(u, x, y, bc) + a - u + r
    fv = d * eps * lap5_bc(v, x, y, bc) + b - r
    return np.concatenate([fu.ravel(), fv.ravel()])

def laju(kap2, J, eps, d):
    """sigma(kap2): nilai eigen terbesar J - kap2 diag(eps, d eps)."""
    tr = J[0, 0] + J[1, 1] - (1 + d) * eps * kap2
    det = (J[0, 0] - eps * kap2) * (J[1, 1] - d * eps * kap2) \
        - J[0, 1] * J[1, 0]
    return ((tr + np.sqrt(tr**2 - 4 * det + 0j)) / 2).real

a, b, d, eps = 0.1, 0.9, 10.0, 5e-4
us, vs = a + b, b / (a + b)**2                    # keadaan seragam
J = np.array([[2 * us * vs - 1, us**2], [-2 * us * vs, -us**2]])
print(f"J = {J.tolist()}, tr J = {np.trace(J):.2f}, "
      f"det J = {np.linalg.det(J):.2f}")
kap2 = np.linspace(0, 1500, 150001)
s = laju(kap2, J, eps, d)
pita = kap2[s > 0]
print(f"pita: {pita.min():.1f} < kappa^2 < {pita.max():.1f}"
      f", terbaik {kap2[s.argmax()]:.1f}, sigma maks {s.max():.5f}")

N = 64
h = 1.0 / N
x = y = np.arange(N + 1) * h              # Neumann: batas disimpan
X, Y = np.meshgrid(x, y, indexing="ij")
bc = (("N", 0.0),) * 4
mm, nn = np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing="ij")
kap2_h = 4 * (np.sin(mm * np.pi * h / 2)**2
           + np.sin(nn * np.pi * h / 2)**2) / h**2
s_h = laju(kap2_h, J, eps, d)
mb, nb = map(int, np.unravel_index(s_h.argmax(), s_h.shape))
print(f"mode diskret tak stabil: {(s_h > 0).sum()}; terbaik (m, n) = "
      f"({mb}, {nb}), sigma = {s_h.max():.5f}")
geseran = [(1, 1), (-1, 1), (1, 2), (-1, 2), (1, 0), (-1, 0)]
pola = pola_roll((2,) + X.shape, geseran, periodik=False)
arg = (X.shape, x, y, bc, a, b, eps, d)

m0, n0 = 7, 3                                     # mode yang diuji
u0 = us + 1e-6 * np.cos(m0 * np.pi * X) * np.cos(n0 * np.pi * Y)
w0 = np.concatenate([u0.ravel(), np.full(X.size, vs)])
tt = np.linspace(0, 100, 11)
sol = solve_ivp(f, (0, 100), w0, method="BDF", t_eval=tt, rtol=1e-10,
                atol=1e-14, jac_sparsity=pola, args=arg)
amp = [abs(dctn(w[:X.size].reshape(X.shape) - us, type=1)[m0, n0])
       for w in sol.y.T]
ukur = np.log(amp[-1] / amp[-5]) / (tt[-1] - tt[-5])
print(f"mode ({m0}, {n0}): laju terukur {ukur:.6f}, diskret "
      f"{s_h[m0, n0]:.6f}, kontinu {laju(np.pi**2 * 58, J, eps, d):.6f}")

rng = np.random.default_rng(16)
u0 = us + 1e-3 * rng.standard_normal(X.shape)
w0 = np.concatenate([u0.ravel(), np.full(X.size, vs)])
t_simpan = [0, 100, 150, 200, 1000]
sol = solve_ivp(f, (0, t_simpan[-1]), w0, method="BDF", rtol=1e-6,
                atol=1e-8, t_eval=t_simpan, jac_sparsity=pola, args=arg)
print(f"pola: nfev {sol.nfev}, njev {sol.njev}, nlu {sol.nlu}")
U = sol.y[:X.size].T.reshape(-1, N + 1, N + 1)
c = dctn(U[-1] - U[-1].mean(), type=1)
daya = c**2 / (c**2).sum()
print("t      min u   maks u")
for tj, uj in zip(t_simpan, U):
    print(f"{tj:4d}  {uj.min():.4f}  {uj.max():.4f}")
dalam = (kap2_h > pita.min()) & (kap2_h < pita.max())
di_pita = daya[dalam].sum()
mt, nt = map(int, np.unravel_index(daya.argmax(), daya.shape))
print(f"t = {t_simpan[-1]}: mode dominan ({mt}, {nt}), kappa^2 = "
      f"{np.pi**2 * (mt**2 + nt**2):.1f}; daya di dalam pita "
      f"{di_pita:.3f}")

fig = plt.figure(figsize=(4.843, 3.3))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
ax = fig.add_subplot(gs[0, :2])
ax.plot(kap2, s, "k-", lw=0.8)
ax.plot(kap2_h.ravel(), s_h.ravel(), "C0.", ms=1.5)
ax.axhline(0, color="0.6", lw=0.5)
ax.set_xlim(0, 1500)
ax.set_ylim(-0.25, 0.08)
ax.set_xlabel(r"$\kappa^2$")
ax.set_ylabel(r"$\sigma$")
ax.set_title("relasi dispersi dan mode diskret")
ax = fig.add_subplot(gs[0, 2:])
pc = ax.pcolormesh(np.arange(21), np.arange(21), daya[:21, :21].T,
                   cmap="magma", norm=PowerNorm(0.3), shading="nearest",
                   rasterized=True)
for qq in (pita.min(), pita.max()):
    th = np.linspace(0, np.pi / 2, 50)
    ax.plot(np.sqrt(qq) / np.pi * np.cos(th),
            np.sqrt(qq) / np.pi * np.sin(th), "w--", lw=0.6)
ax.set_aspect("equal")
ax.set_xlabel("$m$")
ax.set_ylabel("$n$")
ax.set_title(f"daya DCT, $t={t_simpan[-1]}$")
fig.colorbar(pc, ax=ax, shrink=0.8, pad=0.03)
for j in range(4):
    ax = fig.add_subplot(gs[1, j])
    pc = ax.pcolormesh(X, Y, U[j + 1], cmap="viridis", vmin=0.4,
                       vmax=1.75, shading="gouraud", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"$u$, $t={t_simpan[j + 1]}$")
fig.colorbar(pc, ax=fig.axes[-4:], shrink=0.7, pad=0.02)
fig.savefig("../gambar/bab16_turing.pdf")
