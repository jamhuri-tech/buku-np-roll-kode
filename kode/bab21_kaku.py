import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.special import jn_zeros, jv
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

def saring(u, lebih=1):
    """Buang mode sudut m > i + lebih di lingkaran ke-i."""
    c = np.fft.rfft(u, axis=1)
    i, m = np.indices(c.shape)
    c[m > i + lebih] = 0.0
    return np.fft.irfft(c, u.shape[1], axis=1)

def f(t, y, shape, r, dr, bc, filter):
    """u_t = lap u, dengan atau tanpa saringan pusat."""
    d = lap_polar(y.reshape(shape), r, dr, bc)
    return (saring(d) if filter else d).ravel()

def per_mode(r, dr, m, Nt, bc):
    """Nilai dan vektor eigen matriks radial simetris untuk mode m."""
    dt = 2 * np.pi / Nt
    k2 = (2 / dt * np.sin(m * dt / 2))**2
    d = -2 / dr**2 - k2 / r**2
    d[-1] += (r[-1] + dr / 2) / r[-1] * hantu(1.0, bc[1], dr) / dr**2
    e = (r[:-1] + dr / 2) / np.sqrt(r[:-1] * r[1:]) / dr**2
    return eigh_tridiagonal(d, e)

def eksak_waktu(u0, t, r, dr, bc):
    """Solusi sistem PDB tanpa galat waktu: FFT lalu mode radial."""
    c = np.fft.rfft(u0, axis=1)
    akar = np.sqrt(r)
    for m in range(c.shape[1]):
        lam, V = per_mode(r, dr, m, u0.shape[1], bc)
        a = V.T @ (akar * c[:, m])
        c[:, m] = V @ (np.exp(lam * t) * a) / akar
    return np.fft.irfft(c, u0.shape[1], axis=1)

def awal(r, th, t=0.0):
    """Jumlah lima mode Bessel dengan arah berbeda-beda."""
    u = 0.0
    for m in range(5):
        al = jn_zeros(m, 1)[0]
        u = u + jv(m, al * r)[:, None] * np.cos(m * th - m) \
            * np.exp(-al**2 * t)
    return u

bc, t_akhir = (None, ("D", 0.0)), 0.02
print("radius spektral dikali dr^2")
print("   N   Nt    penuh       16/dt^2     disaring")
for N in (16, 32, 64):
    r, dr, th = grid_polar(N, 2 * N)
    lam = [-per_mode(r, dr, m, 2 * N, bc)[0][0] for m in range(N + 1)]
    A = matriks_polar(r, dr, 2 * N, bc)
    F = np.array([saring(e.reshape(N, 2 * N)).ravel()
                  for e in np.eye(2 * N * N)]) if N < 64 else None
    s = "      -" if F is None else \
        f"{-np.linalg.eigvals(F @ A @ F).real.min() * dr**2:7.2f}"
    print(f"{N:4d} {2 * N:4d}   {max(lam) * dr**2:9.2f}   "
          f"{16 / th[1]**2:9.2f}   {s}")

print("u_t = lap u sampai t = 0.02, lima mode: galat dan nfev")
print("   N   BDF              RK45               RK45 + saringan   "
      "FFT + mode")
for N in (16, 32, 64):
    r, dr, th = grid_polar(N, 2 * N)
    u0, ref = awal(r, th), awal(r, th, t_akhir)
    J = matriks_polar(r, dr, 2 * N, bc)
    teks = f"{N:4d}  "
    for ppg, saringan in (("BDF", False), ("RK45", False),
                          ("RK45", True)):
        if N == 64 and ppg == "RK45" and not saringan:
            teks += "        -          "
            continue
        opsi = dict(jac=J) if ppg == "BDF" else {}
        y0 = saring(u0) if saringan else u0
        sol = solve_ivp(f, (0, t_akhir), y0.ravel(), method=ppg,
                        t_eval=[t_akhir], rtol=1e-6, atol=1e-8,
                        args=(u0.shape, r, dr, bc, saringan), **opsi)
        e = np.abs(sol.y[:, 0] - ref.ravel()).max()
        teks += f" {e:.2e} ({sol.nfev:6d})"
    e = np.abs(eksak_waktu(u0, t_akhir, r, dr, bc) - ref).max()
    print(teks + f"  {e:.2e}")

# Mode sudut di setiap lingkaran, dan bagian yang dibuang saringan
N = 32
r, dr, th = grid_polar(N, 2 * N)
X, Y = r[:, None] * np.cos(th), r[:, None] * np.sin(th)
u = np.exp(-((X - 0.3)**2 + (Y - 0.1)**2) / (2 * 0.15**2))
c = np.abs(np.fft.rfft(u, axis=1)) / N
print(f"pulsa Gauss: |u - saring(u)| maksimum "
      f"{np.abs(u - saring(u)).max():.1e} (N = 32), ", end="")
r, dr, th = grid_polar(2 * N, 4 * N)
X, Y = r[:, None] * np.cos(th), r[:, None] * np.sin(th)
u = np.exp(-((X - 0.3)**2 + (Y - 0.1)**2) / (2 * 0.15**2))
print(f"{np.abs(u - saring(u)).max():.1e} (N = 64)")

fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2),
                        width_ratios=[1, 1.1])
r, dr, th = grid_polar(6, 12)
s = np.linspace(0, 2 * np.pi, 200)
for k in range(1, 7):
    axs[0].plot(k * dr * np.cos(s), k * dr * np.sin(s), "-",
                color="0.75", lw=0.5)
for t in th:
    axs[0].plot([0, np.cos(t)], [0, np.sin(t)], "-", color="0.75",
                lw=0.5)
xx, yy = r[:, None] * np.cos(th + th[1] / 2), \
    r[:, None] * np.sin(th + th[1] / 2)
axs[0].plot(xx, yy, "k.", ms=2.5)
axs[0].plot(xx[0], yy[0], "C3.", ms=3.5)
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
           xticks=[-1, 0, 1], yticks=[-1, 0, 1])
i, m = np.indices(c.shape)
pc = axs[1].pcolormesh(m[0], i[:, 0], np.log10(np.maximum(c, 1e-16)),
                       vmin=-16, vmax=0, shading="nearest",
                       rasterized=True)
axs[1].plot([1.5, 32.5], [-0.5, 30.5], "w--", lw=0.8)
axs[1].set(xlabel="mode sudut $m$", ylabel="lingkaran ke-$i$",
           xlim=(-0.5, 32.5), ylim=(-0.5, 31.5))
fig.colorbar(pc, ax=axs[1], label=r"$\log_{10}$ amplitudo")
fig.savefig("../gambar/bab21_kaku.pdf")
