import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def hantu(u, sisi, h):
    """Ghost point grid sel: ("D", g), ("N", p), ("R", (b, u_inf))."""
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + h * data
    b, u_inf = data[0] * h, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def tetangga(u, axis, h, kiri, kanan):
    """np.roll ke dua arah, lalu koreksi lapis tepinya."""
    um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
    w = np.moveaxis(u, axis, 0)
    np.moveaxis(um, axis, 0)[0] = hantu(w[0], kiri, h)
    np.moveaxis(up, axis, 0)[-1] = hantu(w[-1], kanan, h)
    return um, up

def koef(u):
    """Koefisien difusi yang bergantung pada u."""
    return 1 + 0.3 * u**2

def f(t, y, shape, h, v, batas, s):
    """u_t = div(k(u) grad u) - v . grad u + u (1 - u) + s."""
    u = y.reshape(shape)
    bc, d = batas(t), u * (1 - u) + s(t)
    for a in range(2):
        um, up = tetangga(u, a, h[a], *bc[2 * a:2 * a + 2])
        k, km, kp = koef(u), koef(um), koef(up)
        d += ((k + kp) * (up - u) - (km + k) * (u - um)) / (2 * h[a]**2)
        d -= v[a] * (up - um) / (2 * h[a])
    return d.ravel()

def manufaktur(rumus, v):
    """Turunkan u, u_x, u_y, dan sumber s dari rumus u(x, y, t)."""
    x, y, t = sp.symbols("x y t")
    u = rumus(x, y, t)
    k = 1 + sp.Rational(3, 10) * u**2
    s = (sp.diff(u, t) - sp.diff(k * sp.diff(u, x), x)
         - sp.diff(k * sp.diff(u, y), y)
         + v[0] * sp.diff(u, x) + v[1] * sp.diff(u, y) - u * (1 - u))
    simbolik = (u, sp.diff(u, x), sp.diff(u, y), s)
    print("operasi dalam rumus u:", sp.count_ops(u),
          "  dalam rumus s:", sp.count_ops(s))
    return [sp.lambdify((x, y, t), e, "numpy", cse=True)
            for e in simbolik]

def rumus(x, y, t):
    """Solusi pilihan: tidak simetris, tidak nol di sisi mana pun."""
    return 1 + sp.exp(-t) * sp.sin(2 * x + 3 * y + 1) / 2 + x * y * t

L, v, beta, t_akhir = (1.0, 0.7), (2.0, -1.0), 2.0, 0.05
um, umx, umy, sm = manufaktur(rumus, v)

# 1) Periksa s tanpa program PDP: turunan numerik di titik acak
rng = np.random.default_rng(26)
x, y, t = rng.random((3, 1000)) * np.array([[L[0]], [L[1]], [1.0]])
e = 1e-3
def q(x, y, t, a):
    """Komponen a dari k(u) grad u, dengan turunan numerik."""
    dx, dy = (e, 0) if a == 0 else (0, e)
    beda = um(x + dx, y + dy, t) - um(x - dx, y - dy, t)
    return koef(um(x, y, t)) * beda / (2 * e)
u = um(x, y, t)
sisa = ((um(x, y, t + e) - um(x, y, t - e)) / (2 * e)
        - (q(x + e, y, t, 0) - q(x - e, y, t, 0)) / (2 * e)
        - (q(x, y + e, t, 1) - q(x, y - e, t, 1)) / (2 * e)
        + v[0] * (um(x + e, y, t) - um(x - e, y, t)) / (2 * e)
        + v[1] * (um(x, y + e, t) - um(x, y - e, t)) / (2 * e)
        - u * (1 - u) - sm(x, y, t))
print(f"s terbesar {np.abs(sm(x, y, t)).max():.2f}, "
      f"selisih dengan turunan numerik {np.abs(sisa).max():.1e}")

# 2) Program PDP: x- Dirichlet, x+ Neumann, y- Robin, y+ Dirichlet
def siapkan(N):
    """Grid N x N sel, argumen f, dan koordinatnya."""
    h = (L[0] / N, L[1] / N)
    x, y = [(np.arange(N) + 0.5) * hh for hh in h]
    X, Y = np.meshgrid(x, y, indexing="ij")
    def batas(t):
        uinf = um(x, 0.0, t) - umy(x, 0.0, t) / beta
        return (("D", um(0.0, y, t)), ("N", umx(L[0], y, t)),
                ("R", (beta, uinf)), ("D", um(x, L[1], t)))
    return X, Y, ((N, N), h, v, batas, lambda t: sm(X, Y, t))

print("  N   sisa tepi   orde   sisa dalam  orde   galat maks  orde"
      "   u_x di x-   orde")
tabel, lama = [], None
for N in (8, 16, 32, 64):
    X, Y, args = siapkan(N)
    h = args[1]
    # sisa pemotongan: f pada solusi eksak dikurangi u_t
    ut = (um(X, Y, 1e-4) - um(X, Y, -1e-4)) / 2e-4
    sisa = np.abs(f(0.0, um(X, Y, 0.0).ravel(), *args)
                  - ut.ravel()).reshape(N, N)
    sol = solve_ivp(f, (0, t_akhir), um(X, Y, 0.0).ravel(),
                    t_eval=[t_akhir], rtol=1e-8, atol=1e-10, args=args)
    u = sol.y[:, -1].reshape(X.shape)
    galat = u - um(X, Y, t_akhir)
    y = Y[0]
    tepi = 2 * (u[0] - um(0.0, y, t_akhir)) / h[0]      # u_x di x = 0
    g = (sisa.max(), sisa[1:-1, 1:-1].max(), np.abs(galat).max(),
         np.abs(tepi - umx(0.0, y, t_akhir)).max())
    orde = ("  -  ",) * 4 if lama is None else [
        f"{np.log2(p / q):5.2f}" for p, q in zip(lama, g)]
    print(f"{N:4d}   " + "   ".join(f"{p:.2e}  {o}"
                                    for p, o in zip(g, orde)))
    tabel.append((N, *g))
    if N == 32:
        simpan = (X, Y, u, galat)
    lama = g

# 3) Gambar
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.2),
                       width_ratios=(1, 1, 1.15))
X, Y, u, galat = simpan
for a, w, judul, peta in ((ax[0], u, "$u$", "viridis"),
                          (ax[1], galat * 1e4, r"galat $\times10^4$",
                           "RdBu_r")):
    c = np.abs(w).max() if peta == "RdBu_r" else None
    im = a.pcolormesh(X, Y, w, cmap=peta, rasterized=True,
                      vmin=None if c is None else -c, vmax=c)
    fig.colorbar(im, ax=a, orientation="horizontal", aspect=14)
    a.set(title=judul, xlabel="$x$", ylabel="$y$", aspect="equal")
T = np.array(tabel)
for k, nama, gaya in ((1, "sisa, tepi", "^-"), (2, "sisa, dalam", "v-"),
                      (4, "$u_x$ di tepi", "s-"), (3, "$u$", "o-")):
    ax[2].loglog(T[:, 0], T[:, k], gaya, ms=3, label=nama)
ax[2].loglog(T[:, 0], 0.04 / T[:, 0]**2, "k:", lw=0.8)
ax[2].text(9, 1e-4, "$h^2$")
ax[2].set(xlabel="$N$", title="konvergensi", xticks=T[:, 0],
          xticklabels=[8, 16, 32, 64])
ax[2].minorticks_off()
ax[2].legend(loc="upper center", bbox_to_anchor=(0.45, -0.32), ncols=2,
             handlelength=1.3, columnspacing=0.8)
fig.savefig("../gambar/bab26_sympy2d.pdf")
