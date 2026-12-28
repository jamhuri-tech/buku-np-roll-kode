import sys
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import sph_harm_y, spherical_jn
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

def grid_sel(N, a, b):
    """Titik tengah N sel di a < x < b dan lebar selnya."""
    h = (b - a) / N
    return a + (np.arange(N) + 0.5) * h, h

def grid_bola(Nt, Np):
    """theta_j = (j + 1/2) pi / Nt (dari kutub utara), phi_k = k dp."""
    return (np.arange(Nt) + 0.5) * np.pi / Nt, \
        np.arange(Np) * 2 * np.pi / Np

def sin_sisi(Nt):
    """sin(theta) di Nt + 1 sisi sel; tepat nol di kedua kutub."""
    s = np.sin(np.arange(Nt + 1) * np.pi / Nt)
    s[0] = s[-1] = 0.0
    return s[:, None]

def lap_permukaan(u):
    """Laplacian permukaan bola satuan; dua sumbu terakhir u: th, ph."""
    Nt, Np = u.shape[-2:]
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)
    um, up = np.roll(u, 1, axis=-2), np.roll(u, -1, axis=-2)
    sth = np.sin((np.arange(Nt) + 0.5) * dt)[:, None]
    d = (s[1:] * (up - u) - s[:-1] * (u - um)) / (sth * dt**2)
    return d + (np.roll(u, 1, axis=-1) - 2 * u
                + np.roll(u, -1, axis=-1)) / (sth * dp)**2

def lap_bola(u, r, dr, bc):
    """Laplacian bola; u (N, Nt, Np), Nt = 1 dan/atau Np = 1 boleh.

    bc = (dalam, luar); dalam None: bola pejal, pusat tanpa koreksi.
    """
    um, up = np.roll(u, 1, axis=0), np.roll(u, -1, axis=0)
    up[-1] = hantu(u[-1], bc[1], dr)
    if bc[0] is not None:
        um[0] = hantu(u[0], bc[0], dr)
    r = r[:, None, None]
    d = ((r + dr / 2)**2 * (up - u) - (r - dr / 2)**2 * (u - um)) / dr**2
    return (d + lap_permukaan(u)) / (r**2 + dr**2 / 12)

def saring_kutub(u, lebih=1):
    """Buang mode m > j + lebih, j nomor baris dari kutub terdekat."""
    Nt, Np = u.shape[-2:]
    c = np.fft.rfft(u, axis=-1)
    j, m = np.indices(c.shape[-2:])
    c[..., m > np.minimum(j, Nt - 1 - j) + lebih] = 0.0
    return np.fft.irfft(c, Np, axis=-1)

def mode_theta(Nt, Np, m):
    """Nilai eigen (menaik) dan vektor eigen matriks theta simetris."""
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)[:, 0]
    sth = np.sin((np.arange(Nt) + 0.5) * dt)
    k2 = (2 / dp * np.sin(m * dp / 2))**2
    d = (s[1:] + s[:-1]) / (sth * dt**2) + k2 / sth**2
    e = -s[1:-1] / np.sqrt(sth[1:] * sth[:-1]) / dt**2
    return eigh_tridiagonal(d, e)

def basis(Nt, Np):
    """Harmonik bola diskret: nilai eigen (m, n) dan vektor (m, j, n).

    Untuk mode m, vektor ke-n mendekati harmonik dengan l = m + n.
    """
    hasil = [mode_theta(Nt, Np, m) for m in range(Np // 2 + 1)]
    return np.array([a for a, _ in hasil]), \
        np.array([V for _, V in hasil])

def ke_harmonik(u, V):
    """u (N, Nt, Np) -> koefisien (m, n, i)."""
    akar = np.sqrt(np.sin(grid_bola(*u.shape[1:])[0]))[:, None]
    c = (np.fft.rfft(u, axis=2) * akar).transpose(2, 1, 0)
    return V.transpose(0, 2, 1) @ c

def dari_harmonik(a, V, Np):
    akar = np.sqrt(np.sin(grid_bola(V.shape[1], Np)[0]))[:, None]
    return np.fft.irfft((V @ a).transpose(2, 1, 0) / akar, Np, axis=2)

def saring_bola(u, V, lebih=1):
    """Di kulit ke-i simpan hanya harmonik dengan l <= i + lebih."""
    a = ke_harmonik(u, V)
    m, n, i = np.indices(a.shape)
    a[m + n > i + lebih] = 0.0
    return dari_harmonik(a, V, u.shape[2])

def eksak_waktu(u0, t, r, dr, luar):
    """Tanpa galat waktu: harmonik diskret, lalu mode radial."""
    lam, V = basis(*u0.shape[1:])
    a = ke_harmonik(u0, V)
    r2, sisi = r**2 + dr**2 / 12, (r + dr / 2)**2 / dr**2
    d0 = -sisi - (r - dr / 2)**2 / dr**2
    d0[-1] += sisi[-1] * hantu(1.0, luar, dr)
    e = sisi[:-1] / np.sqrt(r2[:-1] * r2[1:])
    for m, n in np.ndindex(lam.shape):
        mu, R = eigh_tridiagonal((d0 - lam[m, n]) / r2, e)
        b = R.T @ (np.sqrt(r2) * a[m, n])
        a[m, n] = R @ (np.exp(mu * t) * b) / np.sqrt(r2)
    return dari_harmonik(a, V, u0.shape[2])

def saringan(nama, V):
    return {"tanpa": lambda d: d, "kutub": saring_kutub,
            "bola": lambda d: saring_bola(d, V)}[nama]

def f(t, y, bentuk, r, dr, bc, saring):
    """u_t = lap u di bola pejal."""
    return saring(lap_bola(y.reshape(bentuk), r, dr, bc)).ravel()

def rho(N, nama):
    """Jari-jari spektral operator tersaring, u = 0 di r = 1."""
    r, dr = grid_sel(N, 0, 1)
    bentuk, V = (N, N, 2 * N), basis(N, 2 * N)[1]
    w = np.sqrt((r**2 + dr**2 / 12)[:, None, None]
                * np.sin(grid_bola(N, 1)[0])[:, None]
                * np.ones(bentuk)).ravel()
    g, bc = saringan(nama, V), (None, ("D", 0.0))

    def kali(x):
        u = g((x.ravel() / w).reshape(bentuk))
        return -w * g(lap_bola(u, r, dr, bc)).ravel()

    op = LinearOperator((w.size, w.size), matvec=kali, dtype=float)
    return eigsh(op, k=1, which="LA", tol=1e-4, v0=np.sin(
        np.arange(w.size)**2 + 1.0), return_eigenvectors=False)[0]

def awal(r, th, ph, t):
    """Jumlah mode j_l(al r) Y_l^m e^(-al^2 t), u = 0 di r = 1."""
    u = 0.0
    for l, m in ((0, 0), (1, 1), (2, 1), (3, 2)):
        al = brentq(lambda z: spherical_jn(l, z), l + 2, l + 4.2)
        y = sph_harm_y(l, m, th[:, None], ph).real
        u = u + spherical_jn(l, al * r)[:, None, None] * y \
            * np.exp(-al**2 * t)
    return u

# 1) Jari-jari spektral
print("jari-jari spektral dikali dr^2")
print("   N   tanpa        saring_kutub   saring_bola")
for N in (6, 8, 12, 16):
    s = [rho(N, nama) / N**2 for nama in ("tanpa", "kutub", "bola")]
    print(f"{N:4d}   {s[0]:10.0f}   {s[1]:10.1f}     {s[2]:8.2f}")

# 2) Empat mode eksak
print("empat mode, t = 0.02: galat maksimum (nfev)")
print("   N   titik  saring_kutub         saring_bola         "
      "mode")
bc, t1 = (None, ("D", 0.0)), 0.02
for N in (8, 12, 16, 24, 32):
    r, dr = grid_sel(N, 0, 1)
    th, ph = grid_bola(N, 2 * N)
    V, ref = basis(N, 2 * N)[1], awal(r, th, ph, t1)
    teks = f"{N:4d}  {ref.size:6d}"
    for nama in ("kutub", "bola"):
        if nama == "kutub" and N > 12:
            teks += "        -          "
            continue
        g = saringan(nama, V)
        w0 = time.perf_counter()
        sol = solve_ivp(f, (0, t1), g(awal(r, th, ph, 0)).ravel(),
                        t_eval=[t1], rtol=1e-5, atol=1e-7,
                        args=(ref.shape, r, dr, bc, g))
        print(f"waktu N={N} {nama}: {time.perf_counter() - w0:.2f} s",
              file=sys.stderr)
        e = np.abs(sol.y[:, 0] - ref.ravel()).max()
        teks += f"   {e:.2e} ({sol.nfev:5d})"
    w0 = time.perf_counter()
    v = eksak_waktu(awal(r, th, ph, 0), t1, r, dr, bc[1])
    print(f"waktu N={N} mode: {time.perf_counter() - w0:.2f} s",
          file=sys.stderr)
    print(teks + f"    {np.abs(v - ref).max():.2e}")

# 3) Turunan pertama di pusat: kulit terdalam, u = e^x sin(2y) + z
print("u_r di kulit terdalam: galat maksimum")
print("   N   seberang   cermin")
for N in (8, 16, 32):
    r, dr = grid_sel(N, 0, 1)
    th, ph = grid_bola(N, 2 * N)
    n = np.array([np.sin(th)[:, None] * np.cos(ph),
                  np.sin(th)[:, None] * np.sin(ph),
                  np.cos(th)[:, None] + 0 * ph])
    g = lambda q: np.exp(q * n[0]) * np.sin(2 * q * n[1]) + q * n[2]
    u, q = np.array([g(r[0]), g(r[1])]), r[0]
    ur = np.exp(q * n[0]) * (n[0] * np.sin(2 * q * n[1]) + 2 * n[1]
                             * np.cos(2 * q * n[1])) + n[2]
    isi = np.roll(u[0][::-1], N, axis=1), u[0]
    print(f"{N:4d}   " + "   ".join(
        f"{np.abs((u[1] - v) / (2 * dr) - ur).max():.2e}" for v in isi))
