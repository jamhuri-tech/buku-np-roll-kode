import sys
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import LinearOperator, cg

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

def div_k3(u, h, ks, bc):
    """div(k grad u); ks[a] = (k sisi minus, k sisi plus) sumbu a."""
    d = np.zeros_like(u)
    for a in range(3):
        um, up = np.roll(u, 1, axis=a), np.roll(u, -1, axis=a)
        w = np.moveaxis(u, a, 0)
        if bc[2 * a] is not None:
            np.moveaxis(um, a, 0)[0] = hantu(w[0], bc[2 * a], h[a])
        if bc[2 * a + 1] is not None:
            np.moveaxis(up, a, 0)[-1] = hantu(w[-1], bc[2 * a + 1], h[a])
        km, kp = ks[a]
        d += (kp * (up - u) - km * (u - um)) / h[a]**2
    return d

def sdirk2(A, s, u, t, dt, prakon, hitung):
    """Satu langkah SDIRK2 (L-stabil) untuk u_t = A u + s(t).

    A dan prakon(r, gdt): fungsi pada array; hitung[0] = iterasi cg.
    """
    g = 1 - np.sqrt(0.5)
    n, shape = u.size, u.shape
    M = LinearOperator((n, n), dtype=float, matvec=lambda v:
                       v - g * dt * A(v.reshape(shape)).ravel())
    P = None if prakon is None else LinearOperator(
        (n, n), dtype=float, matvec=lambda r:
        prakon(r.reshape(shape), g * dt).ravel())

    def tahap(y, ts, tebak):
        def catat(v):
            hitung[0] += 1
        b = A(y) + s(ts)
        k, info = cg(M, b.ravel(), x0=tebak, rtol=1e-6, maxiter=5000,
                     M=P, callback=catat)
        assert info == 0
        return k.reshape(shape)

    k1 = tahap(u, t + g * dt, None)
    k2 = tahap(u + (1 - g) * dt * k1, t + dt, k1.ravel())
    return u + dt * ((1 - g) * k1 + g * k2)

def jalan(A, s, u, t_akhir, n, prakon=None):
    """n langkah SDIRK2; kembalikan u dan banyaknya iterasi cg."""
    dt, hitung = t_akhir / n, [0]
    for i in range(n):
        u = sdirk2(A, s, u, i * dt, dt, prakon, hitung)
    return u, hitung[0]

# Masalah: k = e^{x+y+z}, u = e^{-t} sin(pi x) sin(pi y) sin(pi z)
def siapkan(N):
    """Grid, operator, sumber, dan solusi eksak untuk N sel per sumbu."""
    x, h = grid_sel(N, 0, 1)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij", sparse=True)
    k = np.exp(X + Y + Z)
    ks = [(k * np.exp(-h / 2), k * np.exp(h / 2))] * 3
    bc, hh = (("D", 0.0),) * 6, (h, h, h)
    p = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)
    q = sum(np.pi * np.cos(np.pi * a) * np.sin(np.pi * b)
            * np.sin(np.pi * c)
            for a, b, c in ((X, Y, Z), (Y, Z, X), (Z, X, Y)))
    bagian = -p - k * (q - 3 * np.pi**2 * p)      # s = e^{-t} bagian
    return (lambda u: div_k3(u, hh, ks, bc),
            lambda t: np.exp(-t) * bagian, p, hh, bc)

def buat_prakon(shape, h, bc, kbar):
    """(I - g dt kbar lap)^{-1} dengan pemisahan mode."""
    lam, V = mode_3d(shape, h, bc)
    return lambda r, gdt: terapkan(1 / (1 - gdt * kbar * lam), r, V)

# 1) Orde waktu SDIRK2 terhadap DOP853 (grid tetap N = 8)
A, s, p, hh, bc = siapkan(8)
f = lambda t, y: (A(y.reshape(p.shape)) + s(t)).ravel()
t_akhir = 0.2
u0 = p + 0.3 * p**3                               # bukan solusi eksak
ref = solve_ivp(f, (0, 0.02), u0.ravel(), method="DOP853",
                rtol=1e-11, atol=1e-13).y[:, -1]
prakon = buat_prakon(p.shape, hh, bc, np.exp(1.5))
print("orde waktu SDIRK2 (N = 8): langkah, galat waktu, orde")
lama = None
for n in (10, 20, 40, 80):
    u, _ = jalan(A, s, u0, 0.02, n, prakon)
    e = np.abs(u.ravel() - ref).max()
    print(f"  {n:3d}  {e:.2e}  "
          + ("  -" if lama is None else f"{np.log2(lama / e):.2f}"))
    lama = e

# 2) Galat dan biaya: cg polos, cg berprakondisi, RK45
print("k = e^(x+y+z), sampai t = 0.2; langkah SDIRK2 = N / 2")
print("  N  langkah  galat      orde   cg/tahap  cg+mode/tahap"
      "  RK45 (nfev)")
lama = None
for N in (8, 16, 32, 64):
    A, s, p, hh, bc = siapkan(N)
    prakon = buat_prakon(p.shape, hh, bc, np.exp(1.5))
    n, teks = N // 2, []
    ref = np.exp(-t_akhir) * p
    for P in (None, prakon):
        if P is None and N > 32:
            teks.append("      -")
            continue
        w0 = time.perf_counter()
        u, it = jalan(A, s, p, t_akhir, n, P)
        print(f"waktu N={N} prakondisi={P is not None}: "
              f"{time.perf_counter() - w0:.2f} s", file=sys.stderr)
        teks.append(f"{it / (2 * n):7.1f}")
    e = np.abs(u - ref).max()
    orde = "  - " if lama is None else f"{np.log2(lama / e):4.2f}"
    lama = e
    rho = 12 * np.exp(3) / hh[0]**2
    rk = f"{6 * rho * t_akhir / 3.31:9.0f} (ramalan)"
    if N <= 16:
        w0 = time.perf_counter()
        sol = solve_ivp(lambda t, y: (A(y.reshape(p.shape))
                                      + s(t)).ravel(),
                        (0, t_akhir), p.ravel(), t_eval=[t_akhir],
                        rtol=1e-6, atol=1e-8)
        print(f"waktu N={N} RK45: {time.perf_counter() - w0:.2f} s",
              file=sys.stderr)
        rk = f"{sol.nfev:9d}"
    print(f" {N:2d}  {n:4d}    {e:.2e}   {orde}  {teks[0]}    "
          f"{teks[1]}     {rk}")
