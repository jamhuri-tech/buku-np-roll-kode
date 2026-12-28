import numpy as np
from scipy.special import erf
import matplotlib.pyplot as plt

def hantu(u, sisi, h):
    """Ghost point grid sel di luar satu tepi.

    sisi: ("D", g) nilai u; ("N", p) turunan ke arah luar domain;
    ("R", (beta, u_inf)) dengan -u_n = beta (u - u_inf). Data berupa
    bilangan atau array sepanjang tepi.
    """
    jenis, data = sisi
    if jenis == "D":
        return 2 * data - u
    if jenis == "N":
        return u + h * data
    b, u_inf = data[0] * h, data[1]
    return ((2 - b) * u + 2 * b * u_inf) / (2 + b)

def lap3(u, h, bc):
    """Laplacian 7 titik; bc = (x-, x+, y-, y+, z-, z+).

    None: entri np.roll dibiarkan (periodik). Data batas: bilangan
    atau array 2D seukuran sisinya.
    """
    d = np.zeros_like(u)
    for axis in range(3):
        um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
        w = np.moveaxis(u, axis, 0)
        if bc[2 * axis] is not None:
            np.moveaxis(um, axis, 0)[0] = hantu(
                w[0], bc[2 * axis], h[axis])
        if bc[2 * axis + 1] is not None:
            np.moveaxis(up, axis, 0)[-1] = hantu(
                w[-1], bc[2 * axis + 1], h[axis])
        d += (um - 2 * u + up) / h[axis]**2
    return d

def nolkan(bc):
    """bc yang sama dengan semua data batas nol."""
    return tuple(None if s is None else
                 (s[0], (s[1][0], 0.0) if s[0] == "R" else 0.0)
                 for s in bc)

def matriks_1d(N, h, kiri, kanan):
    """Matriks turunan kedua satu sumbu, data batas nol (N >= 3)."""
    I = np.eye(N)
    T = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, kiri), (-1, 0, kanan)):
        if sisi is not None:
            T[tepi, lawan] = 0.0
            T[tepi, tepi] += hantu(1.0, sisi, h)
    return T / h**2

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def kali(V, u, axis):
    """Kalikan matriks V dengan array u sepanjang satu sumbu."""
    return np.moveaxis(np.tensordot(V, u, axes=(1, axis)), 0, axis)

def mode_3d(shape, h, bc):
    """Nilai eigen lap3 (array 3D) dan vektor eigen tiap sumbu."""
    bc = nolkan(bc)
    lam, V = zip(*[np.linalg.eigh(matriks_1d(shape[a], h[a],
                                             *bc[2 * a:2 * a + 2]))
                   for a in range(3)])
    return lam[0][:, None, None] + lam[1][:, None] + lam[2], V

def terapkan(g, u, V):
    """g(A) u, dengan g array nilai fungsi pada nilai eigen."""
    for a in range(3):
        u = kali(V[a].T, u, a)
    u = g * u
    for a in range(3):
        u = kali(V[a], u, a)
    return u

def selisih(sumbu, a):
    """Komponen x - a dan jaraknya r."""
    d = [(sumbu[0] - a[0])[:, None, None],
         (sumbu[1] - a[1])[:, None], sumbu[2] - a[2]]
    return d, np.sqrt(d[0]**2 + d[1]**2 + d[2]**2)

def sumber(sumbu, muatan, sig):
    """Rapat muatan: jumlah awan Gauss dengan lebar sig."""
    return sum(q * np.exp(-selisih(sumbu, a)[1]**2 / (2 * sig**2))
               for q, a in muatan) / (2 * np.pi * sig**2)**1.5

def eksak(sumbu, muatan, sig):
    """Potensial awan Gauss di ruang tak terbatas."""
    u = 0.0
    for q, a in muatan:
        r = selisih(sumbu, a)[1]
        u = u + q * erf(r / (np.sqrt(2) * sig)) / (4 * np.pi * r)
    return u

def momen(s, sumbu, vol):
    """Muatan total, dipol, dan kuadrupol tanpa jejak dari s."""
    X = np.meshgrid(*sumbu, indexing="ij")
    q = s.sum() * vol
    p = np.array([(s * x).sum() for x in X]) * vol
    r2 = sum(x**2 for x in X)
    Q = np.array([[(s * (3 * X[i] * X[j] - (i == j) * r2)).sum()
                   for j in range(3)] for i in range(3)]) * vol
    return q, p, Q

def jauh(sumbu, q, p, Q, orde):
    """Uraian multipol di sekitar titik asal sampai orde tertentu."""
    x, r = selisih(sumbu, (0, 0, 0))
    u = q / r
    if orde > 0:
        u = u + sum(p[i] * x[i] for i in range(3)) / r**3
    if orde > 1:
        u = u + sum(Q[i, j] * x[i] * x[j] for i in range(3)
                    for j in range(3)) / (2 * r**5)
    return u / (4 * np.pi)

def batas(sumbu, l, nilai):
    """Data Dirichlet nilai(sumbu) di keenam sisi kubus |x| < l."""
    bc = []
    for a in range(3):
        for s in (-l, l):
            t = list(sumbu)
            t[a] = np.array([s])
            bc.append(("D", np.moveaxis(nilai(t), a, 0)[0]))
    return tuple(bc)

def selesaikan(muatan, sig, l, N, orde):
    """Poisson di kubus |x| < l.

    orde: None (u = 0 di sisi), 0, 1, 2 (multipol), atau "eksak".
    """
    x, h = grid_sel(N, -l, l)
    sumbu, n, h = (x,) * 3, (N,) * 3, (h,) * 3
    s = sumber(sumbu, muatan, sig)
    bc = (("D", 0.0),) * 6
    lam, V = mode_3d(n, h, bc)
    if orde == "eksak":
        bc = batas(sumbu, l, lambda t: eksak(t, muatan, sig))
    elif orde is not None:
        m = momen(s, sumbu, np.prod(h))
        bc = batas(sumbu, l, lambda t: jauh(t, *m, orde))
    b = s + lap3(np.zeros(n), h, bc)
    return sumbu, s, terapkan(-1 / lam, b, V)

# 1) Galat pemotongan domain pada sisi x = l, h = 0.05
sig = 0.15
muatan = [(2.0, (0.3, 0.1, 0.0)), (-1.0, (-0.3, 0.0, 0.2))]
nama = {None: "u = 0", 0: "monopol", 1: "+ dipol", 2: "+ kuadrupol"}
print("galat maks data di sisi x = l, h = 0.05")
print("data batas    l = 1      l = 2      l = 3     laju (2 ke 3)")
for orde in nama:
    e = []
    for l in (1, 2, 3):
        x = grid_sel(40 * l, -l, l)[0]
        s = sumber((x,) * 3, muatan, sig)
        m = momen(s, (x,) * 3, 0.05**3)
        t = [np.array([float(l)]), x, x]
        tiru = 0.0 if orde is None else jauh(t, *m, orde)
        e.append(np.abs(tiru - eksak(t, muatan, sig)).max())
    print(f"{nama[orde]:11s}", "  ".join(f"{v:.2e} " for v in e),
          f"  l^-{np.log(e[1] / e[2]) / np.log(1.5):.2f}")

# 2) Galat di dalam kubus l = 1 ketika h diperkecil
print("galat maks di seluruh kubus l = 1")
print("   N   " + "  ".join(f"{v:11s}" for v in nama.values())
      + "  eksak")
for N in (20, 40, 80, 120):
    e = []
    for orde in (*nama, "eksak"):
        sumbu, s, u = selesaikan(muatan, sig, 1.0, N, orde)
        e.append(np.abs(u - eksak(sumbu, muatan, sig)).max())
    print(f"{N:4d}   " + "  ".join(f"{v:.2e}   " for v in e))

# 3) Hukum Coulomb dari energi: 0.5 * jumlah s u h^3
def energi(muatan, sig, l, N):
    """Energi elektrostatik di dalam kubus."""
    sumbu, s, u = selesaikan(muatan, sig, l, N, 2)
    return 0.5 * (s * u).sum() * (2 * l / N)**3

sendiri = energi([(1.0, (0.0, 0.0, 0.0))], sig, 1.5, 96)
print(f"energi satu awan {sendiri:.6f}, teori "
      f"{1 / (8 * np.pi**1.5 * sig):.6f}")
print("jarak   energi antarmuatan   teori         1/(4 pi d)")
for d in (0.2, 0.4, 0.8, 1.2):
    w = energi([(1.0, (-d / 2, 0, 0)), (1.0, (d / 2, 0, 0))], sig,
               1.5, 96) - 2 * sendiri
    v = 1 / (4 * np.pi * d)
    print(f"{d:4.1f}       {w:.6f}         {v * erf(d / (2 * sig)):.6f}"
          f"      {v:.6f}")

# 4) Gambar di bidang z = 0
fig, ax = plt.subplots(1, 3, figsize=(4.843, 2.15), sharey=True)
for a, orde, judul in ((ax[0], 2, "$u$, data multipol"),
                       (ax[1], None, "galat, $u=0$ di sisi"),
                       (ax[2], 2, "galat, data multipol")):
    sumbu, s, u = selesaikan(muatan, sig, 1.0, 80, orde)
    if a is not ax[0]:
        u = np.abs(u - eksak(sumbu, muatan, sig))
    x, w = sumbu[0], u[:, :, 40].T
    if a is ax[0]:
        c = a.contourf(x, x, w, cmap="RdBu_r",
                       levels=np.linspace(-0.8, 0.8, 17))
        gy, gx = np.gradient(-w, x, x)
        a.streamplot(x, x, gx, gy, density=0.6, linewidth=0.5,
                     arrowsize=0.5, color="k")
        a.set_ylabel("$y$")
    else:
        c = a.pcolormesh(x, x, w, cmap="viridis", norm="log", vmin=1e-5,
                         vmax=1e-1, rasterized=True)
    a.set(aspect="equal", xlabel="$x$", title=judul, xlim=(-1, 1),
          ylim=(-1, 1))
    fig.colorbar(c, ax=a, orientation="horizontal",
                 ticks=[-0.8, 0, 0.8] if a is ax[0]
                 else [1e-5, 1e-3, 0.1])
fig.savefig("../gambar/bab25_bebas.pdf")
