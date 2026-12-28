import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.special import jn_zeros, jnp_zeros, jv
import matplotlib.pyplot as plt

def hantu(u, sisi, dr):
    """Ghost point grid sel di luar tepi lingkaran.

    sisi: ("D", g) nilai u; ("N", p) turunan ke arah luar domain;
    ("R", (beta, u_inf)) dengan -u_n = beta (u - u_inf). Data berupa
    bilangan atau array sepanjang theta.
    """
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + dr * data
    b, u_inf = data[0] * dr, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def lap_polar(u, r, dr, bc):
    """Laplacian polar 5 titik; bc = (dalam, luar), dalam None: pusat."""
    um = np.roll(u, 1, axis=0)
    up = np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r, dt = r[:, None], 2 * np.pi / u.shape[1]
    radial = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r
    sudut = np.roll(u, 1, axis=1) - 2 * u + np.roll(u, -1, axis=1)
    return radial / dr**2 + sudut / (r * dt)**2

def grid_polar(N, Nt, a=0.0, b=1.0):
    """r_i = a + (i + 1/2) dr di a < r < b dan theta_k = k dt."""
    dr = (b - a) / N
    r = a + (np.arange(N) + 0.5) * dr
    return r, dr, np.arange(Nt) * 2 * np.pi / Nt

def matriks_polar(r, dr, Nt, bc):
    """Matriks sparse lap_polar dengan data batas nol."""
    nol = [None if s is None else
           (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0) for s in bc]
    kiri, kanan = (r - dr / 2) / r, (r + dr / 2) / r
    d = np.outer(-kiri - kanan, np.ones(Nt))
    d[-1] += kanan[-1] * hantu(1.0, nol[1], dr)
    if nol[0] is not None:
        d[0] += kiri[0] * hantu(1.0, nol[0], dr)
    R = sparse.diags([kiri[1:], kanan[:-1]], [-1, 1]) / dr**2
    I = np.eye(Nt)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    T = sparse.csr_matrix(T) / (2 * np.pi / Nt)**2
    return (sparse.kron(R, sparse.eye(Nt))
            + sparse.diags(d.ravel() / dr**2)
            + sparse.kron(sparse.diags(1 / r**2), T)).tocsc()

def f(t, y, shape, r, dr, bc, D):
    """u_t = D lap u di piringan atau cincin."""
    return D * lap_polar(y.reshape(shape), r, dr, bc).ravel()

def panas(u0, r, dr, bc, D, t_eval):
    """BDF dengan Jacobian tetap D * matriks_polar."""
    J = D * matriks_polar(r, dr, u0.shape[1], bc)
    sol = solve_ivp(f, (0, t_eval[-1]), u0.ravel(), method="BDF",
                    t_eval=t_eval, jac=J, rtol=1e-7, atol=1e-9,
                    args=(u0.shape, r, dr, bc, D))
    return sol.y.T.reshape(-1, *u0.shape), sol

# 1) Mode Bessel dengan tepi u = 0 dan tepi terisolasi
D, t_akhir = 0.1, 1.0
print("mode J_m(alpha r) cos(m th) exp(-D alpha^2 t), t = 1")
print("  tepi      (m, n)   alpha      N = 16     32         64"
      "         orde")
for nama, jenis, akar in (("u = 0", "D", jn_zeros),
                          ("u_r = 0", "N", jnp_zeros)):
    for m, n in ((0, 1), (1, 1), (2, 1), (1, 2)):
        al = akar(m, n)[-1]
        e = []
        for N in (16, 32, 64):
            r, dr, th = grid_polar(N, 2 * N)
            p = jv(m, al * r)[:, None] * np.cos(m * th)
            u = panas(p, r, dr, (None, (jenis, 0.0)), D, [t_akhir])[0]
            e.append(np.abs(u[0] - p * np.exp(-D * al**2
                                              * t_akhir)).max())
        print(f"  {nama:8s}  ({m}, {n})  {al:8.5f}   "
              + "   ".join(f"{v:.2e}" for v in e)
              + f"   {np.log2(e[1] / e[2]):.2f}")

# 2) Piringan terisolasi dengan bercak panas: kalor kekal
N = 48
r, dr, th = grid_polar(N, 2 * N)
X, Y = r[:, None] * np.cos(th), r[:, None] * np.sin(th)
luas = r[:, None] * dr * th[1] * np.ones(th.size)
u0 = np.exp(-((X - 0.45)**2 + Y**2) / (2 * 0.12**2))
v, sol = panas(u0, r, dr, (None, ("N", 0.0)), D, [0.0, 0.2, 1.0, 8.0])
kalor = np.sum(luas * v, axis=(1, 2))
print(f"bercak panas, tepi terisolasi: luas = pi ({1:d} +"
      f" {luas.sum() / np.pi - 1:.0e})")
print("     t     kalor / kalor awal - 1    maks u - min u   "
      "rata-rata tanpa bobot")
for t, k, w in zip(sol.t, kalor, v):
    print(f"  {t:5.1f}        {k / kalor[0] - 1:9.1e}          "
          f"{np.ptp(w):.5f}          {w.mean():.5f}")

# 3) Setengah tepi panas, setengah tepi dingin
def tunak(X, Y):
    """Rumus Poisson: u = 1 di tepi atas, 0 di tepi bawah."""
    return 0.5 + np.arctan2(2 * Y, 1 - X**2 - Y**2) / np.pi

print("tepi atas u = 1, tepi bawah u = 0; galat keadaan tunak")
print("   N    u di pusat         r < 1/2    orde   seluruhnya")
lama = None
for N in (24, 48, 96):
    r, dr, th = grid_polar(N, 2 * N)
    th = th + th[1] / 2                  # loncatan di antara dua titik
    X, Y = r[:, None] * np.cos(th), r[:, None] * np.sin(th)
    bc = (None, ("D", np.where(np.sin(th) > 0, 1.0, 0.0)))
    w, sol = panas(0 * X, r, dr, bc, D, [0.1, 0.5, 2.0, 40.0])
    e = np.abs(w[-1] - tunak(X, Y))
    dalam = e[r < 0.5].max()
    orde = f"{np.log2(lama / dalam):.2f}" if lama else "  - "
    lama = dalam
    print(f"{N:4d}   {w[-1][0].mean():.10f}   {dalam:.2e}   {orde}   "
          f"{e.max():.2e}")

fig, axs = plt.subplots(2, 4, figsize=(4.843, 2.75), sharex=True,
                        sharey=True)
tt = np.append(th, th[0] + 2 * np.pi)
r2, _, th2 = grid_polar(48, 96)
tt2 = np.append(th2, 2 * np.pi)
for ax, u, t in zip(axs[0], v, ("0", "0.2", "1", "8")):
    pa = ax.pcolormesh(r2[:, None] * np.cos(tt2),
                       r2[:, None] * np.sin(tt2), np.c_[u, u[:, 0]],
                       cmap="magma", vmin=0, vmax=0.2,
                       shading="gouraud", rasterized=True)
    ax.set_title(f"$t={t}$")
for ax, u, t in zip(axs[1], w, ("0.1", "0.5", "2", "40")):
    xx, yy = r[:, None] * np.cos(tt), r[:, None] * np.sin(tt)
    uu = np.c_[u, u[:, 0]]
    pb = ax.pcolormesh(xx, yy, uu, cmap="magma", vmin=0, vmax=1,
                       shading="gouraud", rasterized=True)
    ax.contour(xx, yy, uu, np.arange(0.1, 0.95, 0.1), colors="w",
               linewidths=0.4)
    ax.set_title(f"$t={t}$")
for ax in axs.flat:
    ax.set(aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
fig.colorbar(pa, ax=axs[0], shrink=0.85, extend="max")
fig.colorbar(pb, ax=axs[1], shrink=0.85)
fig.supxlabel("$x$", fontsize=8)
fig.supylabel("$y$", fontsize=8)
fig.savefig("../gambar/bab21_panas.pdf")
