import sys
import time
import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import splu
from scipy.special import jn_zeros, jv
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

def lap_silinder(u, r, dr, dz, bc):
    """Laplacian silinder; u berukuran (N, Nz) atau (N, Nt, Nz).

    bc = (dalam, luar, bawah, atas). None: entri np.roll dibiarkan,
    yaitu sumbu untuk dalam dan periodik untuk bawah dan atas.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    zm, zp = np.roll(u, 1, axis=-1), np.roll(u, -1, axis=-1)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    if bc[2] is not None:
        zm[..., 0] = hantu(u[..., 0], bc[2], dz)
    if bc[3] is not None:
        zp[..., -1] = hantu(u[..., -1], bc[3], dz)
    r = r.reshape(-1, *[1] * (u.ndim - 1))
    d = ((r + dr / 2) * (up - u) - (r - dr / 2) * (u - um)) / r / dr**2
    d = d + (zm - 2 * u + zp) / dz**2
    if u.ndim == 3:
        dt = 2 * np.pi / u.shape[1]
        d = d + (np.roll(u, 1, axis=1) - 2 * u
                 + np.roll(u, -1, axis=1)) / (r * dt)**2
    return d

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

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

def matriks_silinder(r, dr, Nt, Nz, dz, bc):
    """Matriks sparse lap_silinder, data batas nol; Nt = 1: (r, z)."""
    I = np.eye(Nz)
    Z = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    for tepi, lawan, sisi in ((0, -1, bc[2]), (-1, 0, bc[3])):
        if sisi is not None:
            nol = (sisi[1][0], 0.0) if sisi[0] == "R" else 0.0
            Z[tepi, lawan] = 0.0
            Z[tepi, tepi] += hantu(1.0, (sisi[0], nol), dz)
    P = matriks_polar(r, dr, Nt, bc[:2])
    return (sparse.kron(P, sparse.eye(Nz)) + sparse.kron(
        sparse.eye(r.size * Nt), sparse.csr_matrix(Z / dz**2))).tocsc()

def saring(u, lebih=1):
    """Buang mode sudut m > i + lebih; u (N, Nt) atau (N, Nt, Nz)."""
    c = np.fft.rfft(u, axis=1)
    i, m = np.indices(c.shape[:2])
    c[m > i + lebih] = 0.0
    return np.fft.irfft(c, u.shape[1], axis=1)

def f(t, y, shape, r, dr, dz, bc, saringan):
    """u_t = lap u di silinder pejal, u berukuran (N, Nt, Nz)."""
    d = lap_silinder(y.reshape(shape), r, dr, dz, bc)
    return (saring(d) if saringan else d).ravel()

def per_mode(r, dr, m, Nt, bc):
    """Nilai dan vektor eigen matriks radial simetris untuk mode m."""
    dt = 2 * np.pi / Nt
    k2 = (2 / dt * np.sin(m * dt / 2))**2
    d = -2 / dr**2 - k2 / r**2
    d[-1] += (r[-1] + dr / 2) / r[-1] * hantu(1.0, bc[1], dr) / dr**2
    e = (r[:-1] + dr / 2) / np.sqrt(r[:-1] * r[1:]) / dr**2
    return eigh_tridiagonal(d, e)

def eksak_waktu(u0, t, r, dr, dz, bc):
    """Tanpa galat waktu: FFT di theta, mode radial, mode aksial."""
    N, Nt, Nz = u0.shape
    d, e = np.full(Nz, -2 / dz**2), np.full(Nz - 1, 1 / dz**2)
    d[0] += hantu(1.0, bc[2], dz) / dz**2
    d[-1] += hantu(1.0, bc[3], dz) / dz**2
    lz, Vz = eigh_tridiagonal(d, e)
    c, akar = np.fft.rfft(u0, axis=1), np.sqrt(r)[:, None]
    for m in range(c.shape[1]):
        lr, V = per_mode(r, dr, m, Nt, bc)
        a = V.T @ (akar * c[:, m]) @ Vz
        a = a * np.exp((lr[:, None] + lz) * t)
        c[:, m] = V @ a @ Vz.T / akar
    return np.fft.irfft(c, Nt, axis=1)

def grid(N, L):
    """N sel radial, 2N sudut, 2N sel aksial."""
    r, dr = grid_sel(N, 0, 1)
    z, dz = grid_sel(2 * N, 0, L)
    return r, dr, np.arange(2 * N) * np.pi / N, z, dz

def mode(r, th, z, al, m, kz):
    """J_m(al r) cos(m th) cos(kz z)."""
    return (jv(m, al * r)[:, None, None] * np.cos(m * th)[:, None]
            * np.cos(kz * z))

# 1) Mode eksak dengan tiga cara
L, t_akhir, m, kz = 2.0, 0.02, 2, np.pi / 2.0
al = jn_zeros(m, 1)[0]
bc = (None, ("D", 0.0), ("N", 0.0), ("N", 0.0))
r, dr, th, z, dz = grid(6, L)
u = np.random.default_rng(1).standard_normal((6, 12, 12))
A = matriks_silinder(r, dr, 12, 12, dz, bc)
beda = A @ u.ravel() - lap_silinder(u, r, dr, dz, bc).ravel()
print(f"matriks vs np.roll: {np.abs(beda).max() * dr**2:.0e}")
print("u_t = lap u, mode J_2 cos(2 theta) cos(pi z / 2): galat dan nfev")
print("   N   titik  BDF             RK45            RK45 tersaring"
      "  mode")
for N in (8, 12, 16, 24, 32):
    r, dr, th, z, dz = grid(N, L)
    p = mode(r, th, z, al, m, kz)
    ref = p * np.exp(-(al**2 + kz**2) * t_akhir)
    teks = f"  {N:2d}  {p.size:6d} "
    for ppg, saringan in (("BDF", False), ("RK45", False),
                          ("RK45", True)):
        if (ppg, saringan) != ("RK45", True) and N > 12:
            teks += "        -       "
            continue
        opsi = dict(jac=matriks_silinder(r, dr, 2 * N, 2 * N, dz, bc)) \
            if ppg == "BDF" else {}
        y0 = saring(p) if saringan else p
        w0 = time.perf_counter()
        sol = solve_ivp(f, (0, t_akhir), y0.ravel(), method=ppg,
                        t_eval=[t_akhir], rtol=1e-6, atol=1e-8,
                        args=(p.shape, r, dr, dz, bc, saringan), **opsi)
        print(f"waktu N={N} {ppg} {saringan}: "
              f"{time.perf_counter() - w0:.2f} s", file=sys.stderr)
        e = np.abs(sol.y[:, 0] - ref.ravel()).max()
        teks += f" {e:.2e} ({sol.nfev:4d})"
    w0 = time.perf_counter()
    e = np.abs(eksak_waktu(p, t_akhir, r, dr, dz, bc) - ref).max()
    print(f"waktu N={N} mode: {time.perf_counter() - w0:.2f} s",
          file=sys.stderr)
    print(teks + f"  {e:.2e}")

# 2) Memori: matriks dan faktor LU
print("memori dalam MB: satu array u, matriks A, faktor L dan U")
print("   N     titik     u        A        LU       isi LU / isi A")
data = []
for N in (6, 8, 12, 16, 20):
    r, dr, th, z, dz = grid(N, L)
    A = matriks_silinder(r, dr, 2 * N, 2 * N, dz, bc)
    w0 = time.perf_counter()
    lu = splu(sparse.eye(A.shape[0], format="csc") - 1e-3 * A)
    print(f"waktu N={N} splu: {time.perf_counter() - w0:.2f} s",
          file=sys.stderr)
    isi = lu.nnz
    print(f"  {N:3d}  {A.shape[0]:7d}   {A.shape[0] * 8e-6:6.2f}   "
          f"{A.nnz * 12e-6:6.2f}   {isi * 12e-6:7.1f}      "
          f"{isi / A.nnz:5.1f}")
    data.append([A.shape[0], A.shape[0] * 8e-6, A.nnz * 12e-6,
                 isi * 12e-6])

data = np.array(data)
fig, ax = plt.subplots(figsize=(3.2, 2.2))
for j, (nama, w) in enumerate((("array $u$", "C0"),
                               (r"$\mathbf{A}$", "k"), ("LU", "C3"))):
    ax.loglog(data[:, 0], data[:, j + 1], "o-", ms=3, color=w,
              label=nama)
n = np.array([2e4, 2e5])
ax.loglog(n, data[-1, 3] * (n / data[-1, 0])**1.6, "C3:")
ax.axhline(8e3, color="0.6", lw=0.6, ls="--")
ax.text(2e3, 1e4, "8 GB", va="bottom")
ax.set(xlabel="banyaknya titik", ylabel="memori (MB)",
       ylim=(3e-3, 5e4))
ax.legend(loc="center right")
fig.savefig("../gambar/bab22_tiga_d.pdf")
