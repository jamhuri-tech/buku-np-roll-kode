import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

def grid_polar(N, Nt, a=0.0, b=1.0):
    """r_i = a + (i + 1/2) dr di a < r < b dan theta_k = k dt."""
    dr = (b - a) / N
    r = a + (np.arange(N) + 0.5) * dr
    return r, dr, np.arange(Nt) * 2 * np.pi / Nt

def roll_r(u, s, luar=0.0, pusat="seberang"):
    """np.roll(u, s, axis=0), lalu koreksi di pusat atau di luar.

    luar: nilai s baris di luar r = b, untuk s < 0. pusat: "seberang"
    (trik pusat) atau "cermin" (tanpa memutar setengah lingkaran).
    """
    v = np.roll(u, s, axis=0)
    if s < 0:
        v[s:] = luar
    putar = u.shape[1] // 2 if pusat == "seberang" else 0
    for j in range(s):
        v[j] = np.roll(u[s - 1 - j], putar)
    return v

def ur(u, dr, luar=0.0, pusat="seberang"):
    """u_r orde 2."""
    up, um = roll_r(u, -1, luar), roll_r(u, 1, 0, pusat)
    return (up - um) / (2 * dr)

def ut(u, dt):
    """u_theta orde 2."""
    return (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dt)

def uji(X, Y):
    """Fungsi mulus beserta u_x, u_y, dan Laplaciannya."""
    e = np.exp(X)
    return (e * np.sin(2 * Y), e * np.sin(2 * Y),
            2 * e * np.cos(2 * Y), -3 * e * np.sin(2 * Y))

def kartesius(r, th):
    return r[:, None] * np.cos(th), r[:, None] * np.sin(th)

# 1) Gradien: galat u_x maksimum untuk tiga isi ghost point pusat
print("u_x = cos(th) u_r - sin(th) u_th / r: galat maksimum")
print("   N   seberang   orde   cermin     salah putar")
lama = None
for N in (16, 32, 64, 128):
    r, dr, th = grid_polar(N, 2 * N)
    X, Y = kartesius(r, th)
    u, ux = uji(X, Y)[:2]
    luar = uji(*kartesius(np.array([1 + dr / 2]), th))[0]
    e = []
    for pusat in ("seberang", "cermin", "polos"):
        g = ur(u, dr, luar, "cermin" if pusat == "polos" else pusat)
        if pusat == "polos":             # um[0] = u[-1], tanpa koreksi
            g[0] = (u[1] - u[-1]) / (2 * dr)
        g = np.cos(th) * g - np.sin(th) * ut(u, th[1]) / r[:, None]
        e.append(np.abs(g - ux).max())
    orde = f"{np.log2(lama / e[0]):.2f}" if lama else "  - "
    lama = e[0]
    print(f"{N:4d}   {e[0]:.2e}   {orde}   {e[1]:.2e}   {e[2]:.2e}")

# 2) Laplacian orde 4: matriks dari roll_r pada nomor titik
def matriks_geser(kol):
    """Matriks sparse G: (G @ v)[r] = v[kol.flat[r]]; kol < 0 -> 0."""
    k = np.ravel(kol)
    r = np.arange(k.size)
    sah = k >= 0
    return sparse.csr_matrix((np.ones(sah.sum()), (r[sah], k[sah])),
                             shape=(k.size, k.size))

def koefisien4(r, dr):
    """Bobot u_rr + u_r / r orde 4 untuk geseran s = 2, 1, 0, -1, -2."""
    a, b = 1 / (12 * dr**2), 1 / (12 * dr * r[:, None])
    return {2: -a + b, 1: 16 * a - 8 * b, 0: -30 * a + 0 * b,
            -1: 16 * a + 8 * b, -2: -a - b}

def lap4(u, r, dr, luar, pusat="seberang"):
    """Laplacian polar orde 4; luar: dua baris nilai di r > 1."""
    dt = 2 * np.pi / u.shape[1]
    d = 0.0
    for s, c in koefisien4(r, dr).items():
        d = d + c * roll_r(u, s, luar[:-s] if s < 0 else 0, pusat)
    for s, c in ((1, 16), (2, -1), (0, -15)):
        d = d + c * (np.roll(u, s, axis=1) + np.roll(u, -s, axis=1)) \
            / (12 * (r[:, None] * dt)**2)
    return d

def matriks4(r, dr, Nt, pusat):
    """Matriks lap4 dengan luar = 0."""
    idx = np.arange(r.size * Nt).reshape(r.size, Nt)
    satu = np.ones(idx.shape)
    dt = 2 * np.pi / Nt
    A = 0
    for s, c in koefisien4(r, dr).items():
        A = A + sparse.diags((c * satu).ravel()) \
            @ matriks_geser(roll_r(idx, s, -1, pusat))
    c = (satu / (12 * (r[:, None] * dt)**2)).ravel()
    for s, b in ((1, 16), (2, -1), (0, -15)):
        A = A + b * sparse.diags(c) \
            @ (matriks_geser(np.roll(idx, s, axis=1))
               + matriks_geser(np.roll(idx, -s, axis=1)))
    return A.tocsc()

print("lap u = s dengan stencil orde 4: galat maksimum u")
print("   N   seberang   orde   cermin     orde")
lama = None
for N in (8, 16, 32, 64):
    r, dr, th = grid_polar(N, 2 * N)
    X, Y = kartesius(r, th)
    u, _, _, s = uji(X, Y)
    luar = uji(*kartesius(1 + (np.arange(2) + 0.5) * dr, th))[0]
    e = []
    for pusat in ("seberang", "cermin"):
        b = s - lap4(0 * u, r, dr, luar, pusat)
        v = spsolve(matriks4(r, dr, 2 * N, pusat), b.ravel())
        e.append(np.abs(v - u.ravel()).max())
    o = ["  - "] * 2 if lama is None else [
        f"{v:.2f}" for v in np.log2(np.array(lama) / e)]
    lama = e
    print(f"{N:4d}   {e[0]:.2e}   {o[0]}   {e[1]:.2e}   {o[1]}")

# 3) Pulsa terbawa angin seragam ke arah +x, menyeberangi pusat
def f(t, y, r, dr, th, pusat):
    """u_t = -(cos(th) u_r - sin(th) u_th / r)."""
    u = y.reshape(r.size, th.size)
    return -(np.cos(th) * ur(u, dr, 0.0, pusat)
             - np.sin(th) * ut(u, th[1]) / r[:, None]).ravel()

def f_flux(t, y, r, dr, th):
    """Persamaan yang sama dalam bentuk konservatif."""
    u = y.reshape(r.size, th.size)
    up = np.roll(u, -1, axis=0)
    up[-1] = 0.0
    q = (r[:, None] + dr / 2) * np.cos(th) * (u + up) / 2
    qm = np.roll(q, 1, axis=0)
    qm[0] = 0.0                           # sisi r = 0 panjangnya nol
    p = -np.sin(th + th[1] / 2) * (u + np.roll(u, -1, axis=1)) / 2
    return -((q - qm) / dr
             + (p - np.roll(p, 1, axis=1)) / th[1]).ravel() \
        / np.repeat(r, th.size)

def pulsa(X, Y, t):
    return np.exp(-((X + 0.4 - t)**2 + (Y - 0.1)**2) / (2 * 0.12**2))

print("pulsa menyeberangi pusat, t = 0.8: galat maksimum (nfev)")
print("   N   seberang         cermin           konservatif")
gambar = {}
for N in (32, 64):
    r, dr, th = grid_polar(N, 2 * N)
    X, Y = kartesius(r, th)
    e = []
    for nama, g, arg in (("seberang", f, ("seberang",)),
                         ("cermin", f, ("cermin",)),
                         ("konservatif", f_flux, ())):
        sol = solve_ivp(g, (0, 0.8), pulsa(X, Y, 0).ravel(),
                        t_eval=[0.4, 0.8], rtol=1e-5, atol=1e-7,
                        args=(r, dr, th, *arg))
        v = sol.y.T.reshape(2, *X.shape)
        e.append(f"{np.abs(v[1] - pulsa(X, Y, 0.8)).max():.2e} "
                 f"({sol.nfev:4d})")
        gambar[N, nama] = v
    print(f"{N:4d}   " + "  ".join(e))

fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.5), sharey=True)
r, dr, th = grid_polar(64, 128)
X, Y = kartesius(r, np.append(th, 0.0))
v = gambar[64, "seberang"], gambar[64, "cermin"]
panel = ((pulsa(X, Y, 0)[:, :-1], "$t=0$"), (v[0][0], "$t=0.4$"),
         (v[0][1], "$t=0.8$"), (v[1][1], "$t=0.8$, cermin"))
for ax, (w, judul) in zip(axs, panel):
    pc = ax.pcolormesh(X, Y, np.c_[w, w[:, 0]], vmin=-1, vmax=1,
                       cmap="RdBu_r", shading="gouraud", rasterized=True)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.4)
    ax.plot(0, 0, "k+", ms=4, mew=0.5)
    ax.set(aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1],
           xlabel="$x$", title=judul)
axs[0].set_ylabel("$y$")
fig.colorbar(pc, ax=axs, shrink=0.8, ticks=[-1, 0, 1])
fig.savefig("../gambar/bab21_pusat.pdf")
