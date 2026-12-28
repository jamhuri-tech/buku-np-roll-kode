import sys
import time
import numpy as np
from scipy.fft import dctn, dstn, idstn
from scipy.integrate import solve_ivp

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

def f(t, y, shape, h, bc):
    """u_t = lap u di dalam balok."""
    return lap3(y.reshape(shape), h, bc).ravel()

# 1) Campuran batas dengan data tidak nol, dibandingkan dengan RK45
rng = np.random.default_rng(1)
shape, h = (10, 12, 14), (0.1, 0.1, 0.1)
bc = (("D", 1.0), ("N", 0.5), ("R", (2.0, 0.3)), ("D", 0.0), None, None)
lam, V = mode_3d(shape, h, bc)
u0, t = rng.standard_normal(shape), 0.05
b = lap3(np.zeros(shape), h, bc)                  # lap3(u) = A u + b
tunak = terapkan(-1 / lam, b, V)
u = tunak + terapkan(np.exp(lam * t), u0 - tunak, V)
sol = solve_ivp(f, (0, t), u0.ravel(), method="DOP853", t_eval=[t],
                rtol=1e-11, atol=1e-13, args=(shape, h, bc))
print(f"lap3(tunak) maks: {np.abs(lap3(tunak, h, bc)).max():.0e}")
print(f"mode vs DOP853:   {np.abs(u.ravel() - sol.y[:, 0]).max():.0e}"
      f"   (nfev {sol.nfev})")

# 2) Transformasi cepat: DST-II untuk D-D, DCT-II untuk N-N
N = 24
s = rng.standard_normal((N, N, N))
m = np.arange(1, N + 1)
lam1 = -4 * N**2 * np.sin(m * np.pi / (2 * N))**2
lam, V = mode_3d(s.shape, (1 / N,) * 3, (("D", 0.0),) * 6)
lamf = lam1[:, None, None] + lam1[:, None] + lam1
beda = terapkan(-1 / lam, s, V) - idstn(-dstn(s, type=2) / lamf, type=2)
print(f"vektor eigen vs DST-II: {np.abs(beda).max():.0e}")
lam, V = mode_3d(s.shape, (1 / N,) * 3, (("N", 0.0),) * 6)
print(f"batas N-N: nilai eigen terdekat ke nol {np.abs(lam).min():.0e},"
      f" DCT-II mode nol = {dctn(s, type=2)[0, 0, 0] / s.sum():.1f}"
      " x jumlah")

# 3) Persamaan panas dari contoh sebelumnya, grid jauh lebih halus
L, t_akhir = (1.0, 1.5, 2.0), 0.05
bc = (("D", 0.0), ("D", 0.0), ("N", 0.0), ("N", 0.0), None, None)
kappa = np.pi * np.array([1 / L[0], 1 / L[1], 2 / L[2]])
print("panas 3D dengan pemisahan mode")
print("  N      titik    galat maks   orde   evaluasi RK45 (ramalan)")
lama = None
for N in (16, 32, 64, 96):
    n = (N, 3 * N // 2, 2 * N)
    (x, hx), (y, hy), (z, hz) = [grid_sel(n[a], 0, L[a])
                                 for a in range(3)]
    u0 = (np.sin(kappa[0] * x)[:, None, None]
          * np.cos(kappa[1] * y)[:, None] * np.cos(kappa[2] * z))
    w0 = time.perf_counter()
    lam, V = mode_3d(n, (hx, hy, hz), bc)
    u = terapkan(np.exp(lam * t_akhir), u0, V)
    print(f"waktu N={N}: {time.perf_counter() - w0:.3f} s",
          file=sys.stderr)
    e = np.abs(u - u0 * np.exp(-(kappa**2).sum() * t_akhir)).max()
    orde = "  -  " if lama is None else \
        f"{np.log(lama[1] / e) / np.log(N / lama[0]):5.2f}"
    print(f"{N:3d}  {u0.size:9d}    {e:.3e}   {orde}   "
          f"{1.2 * 6 * 12 * N**2 * t_akhir / 3.31:8.0f}")
    lama = (N, e)

# 4) Poisson dengan data di keenam sisi (sol dari contoh kedua)
sol = lambda x, y, z: np.exp(x + y / 2) * np.sin(z + x * y)

def turunan(x, y, z):
    """Gradien sol."""
    e, a = np.exp(x + y / 2), z + x * y
    return (e * (np.sin(a) + y * np.cos(a)),
            e * (np.sin(a) / 2 + x * np.cos(a)), e * np.cos(a))

def lap_sol(x, y, z):
    """Laplacian sol."""
    e, a = np.exp(x + y / 2), z + x * y
    return e * ((1.25 - x**2 - y**2 - 1) * np.sin(a)
                + (2 * y + x) * np.cos(a))

def data_batas(jenis, x, y, z, L):
    """Enam entri bc dari sol; jenis: string enam huruf D, N, R."""
    bc = []
    for a in range(6):
        axis, luar = a // 2, a % 2
        t = [q for q in np.meshgrid(x, y, z, indexing="ij")]
        t = [np.moveaxis(q, axis, 0)[0].copy() for q in t]
        t[axis][:] = L[axis] * luar
        un = (2 * luar - 1) * turunan(*t)[axis]
        if jenis[a] == "D":
            bc.append(("D", sol(*t)))
        elif jenis[a] == "N":
            bc.append(("N", un))
        else:                                 # u_inf = u + u_n / beta
            bc.append(("R", (2.0, sol(*t) + un / 2.0)))
    return tuple(bc)

L = (1.0, 1.5, 0.5)
print("Poisson, batas DNRDNR: galat maks dan rms, residu relatif")
for N in (32, 64, 128):
    n = (N, 3 * N // 2, N // 2)
    (x, hx), (y, hy), (z, hz) = [grid_sel(n[a], 0, L[a])
                                 for a in range(3)]
    h = (hx, hy, hz)
    X = np.meshgrid(x, y, z, indexing="ij")
    bc, s = data_batas("DNRDNR", x, y, z, L), -lap_sol(*X)
    w0 = time.perf_counter()
    lam, V = mode_3d(n, h, bc)
    b = s + lap3(np.zeros(n), h, bc)
    v = terapkan(-1 / lam, b, V)
    print(f"waktu Poisson N={N}: {time.perf_counter() - w0:.3f} s",
          file=sys.stderr)
    e = v - sol(*X)
    r = np.abs(s + lap3(v, h, bc)).max() / np.abs(b).max()
    print(f"{N:4d}   {np.abs(e).max():.2e}   "
          f"{np.sqrt(np.mean(e**2)):.2e}   {r:.0e}")
