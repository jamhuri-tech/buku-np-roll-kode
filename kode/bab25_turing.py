import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.ndimage import label
from skimage.measure import marching_cubes
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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

def reaksi(w, a, b):
    """Schnakenberg; w = (u, v) berukuran (2, Nx, Ny, Nz)."""
    r = w[0]**2 * w[1]
    return np.stack([a - w[0] + r, b - r])

def f(t, y, shape, h, bc, a, b, eps, d):
    """Ruas kanan lengkap untuk solve_ivp."""
    w = y.reshape((2,) + shape)
    dw = reaksi(w, a, b)
    dw[0] += eps * lap3(w[0], h, bc)
    dw[1] += d * eps * lap3(w[1], h, bc)
    return dw.ravel()

def dua(g, w, V):
    """terapkan untuk kedua medan; g = (g_u, g_v)."""
    return np.stack([terapkan(g[0], w[0], V), terapkan(g[1], w[1], V)])

def sbdf2(w, dt, n, lam, V, a, b, eps, d, simpan=()):
    """Difusi implisit, reaksi eksplisit, n langkah."""
    gam = [dt * eps * lam, dt * d * eps * lam]
    r0, hasil = reaksi(w, a, b), {0: w}
    baru = dua([1 / (1 - q) for q in gam], w + dt * r0, V)
    g = [1 / (1.5 - q) for q in gam]
    for m in range(1, n):
        if m in simpan:
            hasil[m] = baru
        r = reaksi(baru, a, b)
        w, baru = baru, dua(g, 2 * baru - w / 2 + dt * (2 * r - r0), V)
        r0 = r
    hasil[n] = baru
    return hasil

def jacobian(a, b):
    """Jacobian reaksi di keadaan seragam."""
    u, v = a + b, b / (a + b)**2
    return np.array([[2 * u * v - 1, u**2], [-2 * u * v, -u**2]])

def laju(lam, a, b, eps, d):
    """Laju tumbuh sigma untuk nilai eigen lam = -kappa^2."""
    J = jacobian(a, b)
    p, q = J[0, 0] + eps * lam, J[1, 1] + d * eps * lam
    det = p * q - J[0, 1] * J[1, 0]
    return ((p + q + np.sqrt((p + q)**2 - 4 * det + 0j)) / 2).real

# 1) Dua kasus: pita yang tidak stabil dan banyaknya mode
kasus = {"labirin": (0.1, 0.9, 8e-4, 10.0),
         "bola": (0.2, 1.3, 8e-4, 30.0)}
N = 32
shape, h, bc = (N,) * 3, (1 / N,) * 3, (("N", 0.0),) * 6
lam, V = mode_3d(shape, h, bc)
lam2 = lam[:, :, -1]                          # mode n_z = 0: kasus 2D
print("kasus      pita kappa^2      sigma maks   mode 2D   mode 3D")
for nama, arg in kasus.items():
    k2 = np.linspace(0, 2000, 200001)
    s = laju(-k2, *arg)
    pita = k2[s > 0]
    print(f"{nama:8s}  {pita.min():6.1f} - {pita.max():6.1f}"
          f"     {s.max():.4f}   {(laju(lam2, *arg) > 0).sum():7d}"
          f"   {(laju(lam, *arg) > 0).sum():7d}")

# 2) Laju tumbuh satu mode: SBDF2 dan pemecahan Strang
def strang(l, dt, a, b, eps, d):
    """Laju tumbuh satu langkah Strang pada mode dengan eigen l."""
    G = np.diag(np.exp(dt / 2 * np.array([eps, d * eps]) * l))
    faktor = np.linalg.eigvals(G @ expm(dt * jacobian(a, b)) @ G)
    return np.log(np.abs(faktor).max()) / dt

x = grid_sel(N, 0, 1)[0]
l = -4 * N**2 * (np.sin(np.pi * np.array([5, 3, 1]) / (2 * N))**2).sum()
c = [np.cos(q * np.pi * x) for q in (5, 3, 1)]
e = c[0][:, None, None] * c[1][:, None] * c[2]
print("laju mode (5, 3, 1):  dt     SBDF2     Strang     diskret")
for nama, arg in kasus.items():
    a, b, eps, d = arg
    awal = np.stack([a + b + 1e-7 * e,
                     np.full(shape, b / (a + b)**2)])
    for dt in (0.4, 0.2, 0.1):
        n1, n2 = round(40 / dt), round(60 / dt)
        hasil = sbdf2(awal, dt, n2, lam, V, *arg, simpan=(n1,))
        amp = [((hasil[n][0] - a - b) * e).sum() for n in (n1, n2)]
        print(f"  {nama:8s}         {dt:.2f}   "
              f"{np.log(amp[1] / amp[0]) / 20:8.5f}  "
              f"{strang(l, dt, *arg):8.5f}   {laju(l, *arg):8.5f}")

# 3) Orde waktu terhadap RK45 pada grid kecil, kondisi awal mulus
n8, h8 = (12,) * 3, (1 / 12,) * 3
lam8, V8 = mode_3d(n8, h8, bc)
x8 = grid_sel(12, 0, 1)[0]
c = [np.cos(q * np.pi * x8) for q in (3, 2, 1)]
u0 = 1 + 0.3 * c[0][:, None, None] * c[1][:, None] * c[2]
awal = np.stack([u0, np.full(n8, 0.9)])
arg = kasus["labirin"]
acuan = solve_ivp(f, (0, 10), awal.ravel(), t_eval=[10.0], rtol=1e-10,
                  atol=1e-12, args=(n8, h8, bc) + arg).y[:, 0]
galat = [np.abs(sbdf2(awal, 10 / n, n, lam8, V8, *arg)[n].ravel()
                - acuan).max() for n in (50, 100, 200, 400)]
print("SBDF2 vs RK45:", "  ".join(f"{q:.2e}" for q in galat),
      "  orde", np.round(np.log2(np.array(galat[:-1]) / galat[1:]), 2))

# 4) Dari derau ke pola
dt, waktu, akhir = 0.1, (50, 100, 200, 500), {}
print("kasus       t     min u    maks u   isi   gumpalan   daya di pita")
for nama, arg in kasus.items():
    a, b = arg[:2]
    rng = np.random.default_rng(25)
    awal = np.stack([a + b + 0.01 * rng.standard_normal(shape),
                     np.full(shape, b / (a + b)**2)])
    hasil = sbdf2(awal, dt, round(waktu[-1] / dt), lam, V, *arg,
                  simpan=[round(t / dt) for t in waktu])
    for t in waktu:
        u = hasil[round(t / dt)][0]
        taraf = (u.min() + u.max()) / 2
        w = u - u.mean()
        for s in range(3):
            w = kali(V[s].T, w, s)
        daya = (w**2)[laju(lam, *arg) > 0].sum() / (w**2).sum()
        print(f"{nama:8s} {t:4d}   {u.min():.4f}   {u.max():.4f}"
              f"   {np.mean(u > taraf):.2f}   {label(u > taraf)[1]:5d}"
              f"      {daya:.3f}")
        akhir[nama, t] = u, taraf

# 5) Isosurface; batas Neumann membuat permukaan terbuka di sisi
def gambar_iso(ax, u, h, taraf, warna):
    """Isosurface grid sel; tepi ditutup lapis bernilai rendah."""
    w = np.pad(u, 1, constant_values=u.min())
    v, seg = marching_cubes(w, taraf, spacing=(h, h, h))[:2]
    m = Poly3DCollection(v[seg] - h / 2, facecolors=warna, shade=True,
                         edgecolors=warna, linewidth=0.2,
                         lightsource=LightSource(225, 45))
    m.set_rasterized(True)
    ax.add_collection3d(m)
    ax.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1), xticks=[], yticks=[],
           zticks=[])
    ax.set_box_aspect((1, 1, 1), zoom=1.1)

fig = plt.figure(figsize=(4.843, 3.5))
for i, (nama, warna) in enumerate((("labirin", "tab:orange"),
                                   ("bola", "tab:green"))):
    for j, t in enumerate((50, 100, 500)):
        ax = fig.add_subplot(2, 3, 3 * i + j + 1, projection="3d")
        gambar_iso(ax, akhir[nama, t][0], 1 / N, akhir[nama, t][1],
                   warna)
        ax.set_title(f"{nama}, $t={t}$")
fig.savefig("../gambar/bab25_turing.pdf")
