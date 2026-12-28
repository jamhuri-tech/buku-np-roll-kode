import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.special import eval_legendre
import matplotlib.pyplot as plt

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

def matriks_permukaan(Nt, Np):
    """Matriks sparse lap_permukaan, urutan ravel (phi tercepat)."""
    dt, dp, s = np.pi / Nt, 2 * np.pi / Np, sin_sisi(Nt)[:, 0]
    sth = np.sin((np.arange(Nt) + 0.5) * dt)
    T = sparse.diags([s[1:-1] / sth[1:], -(s[1:] + s[:-1]) / sth,
                      s[1:-1] / sth[:-1]], [-1, 0, 1]) / dt**2
    I = np.eye(Np)
    P = np.roll(I, 1, axis=0) - 2 * I + np.roll(I, -1, axis=0)
    return (sparse.kron(T, sparse.eye(Np)) + sparse.kron(
        sparse.diags(1 / (sth * dp)**2),
        sparse.csr_matrix(P))).tocsc()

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

def eksak_waktu(u0, t):
    """Solusi sistem PDB tanpa galat waktu: FFT lalu mode theta."""
    Nt, Np = u0.shape
    c = np.fft.rfft(u0, axis=1)
    akar = np.sqrt(np.sin(grid_bola(Nt, Np)[0]))
    for m in range(c.shape[1]):
        lam, V = mode_theta(Nt, Np, m)
        a = V.T @ (akar * c[:, m])
        c[:, m] = V @ (np.exp(-lam * t) * a) / akar
    return np.fft.irfft(c, Np, axis=1)

def f(t, y, bentuk, saringan):
    """u_t = lap u di permukaan bola satuan."""
    d = lap_permukaan(y.reshape(bentuk))
    return (saring_kutub(d) if saringan else d).ravel()

def titik_panas(th, ph, t, th0, ph0, n=60):
    """Panas satu satuan yang dilepas di (th0, ph0) pada t = 0."""
    c = np.cos(th)[:, None] * np.cos(th0) \
        + np.sin(th)[:, None] * np.sin(th0) * np.cos(ph - ph0)
    return sum((2 * l + 1) / (4 * np.pi) * np.exp(-l * (l + 1) * t)
               * eval_legendre(l, c) for l in range(n))

# 1) Jari-jari spektral
print("jari-jari spektral dikali dth^2")
print("   N   penuh       16/dph^2    disaring")
for N in (8, 16, 32, 64):
    dt = np.pi / N
    lam = max(mode_theta(N, 2 * N, m)[0][-1] for m in range(N + 1))
    teks = "      -"
    if N <= 16:
        n = 2 * N * N
        F = saring_kutub(np.eye(n).reshape(-1, N, 2 * N)).reshape(n, n)
        B = F @ (matriks_permukaan(N, 2 * N) @ F)
        teks = f"{-np.linalg.eigvals(B).real.min() * dt**2:7.2f}"
    print(f"{N:4d}   {lam * dt**2:9.2f}   {16 / dt**2:9.2f}   {teks}")

# 2) Titik panas di tiga tempat, t = 0.05 sampai 0.15
print("titik panas, t = 0.05 sampai 0.15: galat maksimum (nfev)")
print("   N   pusat di    BDF         RK45                "
      "RK45 + saringan    FFT")
t0, t1, ph0 = 0.05, 0.15, 1.0
for N in (16, 32, 64):
    th, ph = grid_bola(N, 2 * N)
    J = matriks_permukaan(N, 2 * N)
    for nama, th0 in (("kutub", 0.0), ("45 der.", np.pi / 4),
                      ("ekuator", np.pi / 2)):
        u0 = titik_panas(th, ph, t0, th0, ph0)
        ref = titik_panas(th, ph, t1, th0, ph0)
        teks = f"{N:4d}   {nama:8s}"
        for ppg, saringan in (("BDF", False), ("RK45", False),
                              ("RK45", True)):
            if N > 16 and ppg == "RK45" and not saringan:
                teks += "         -         "
                continue
            opsi = dict(jac=J) if ppg == "BDF" else {}
            y0 = saring_kutub(u0) if saringan else u0
            sol = solve_ivp(f, (0, t1 - t0), y0.ravel(), method=ppg,
                            t_eval=[t1 - t0], rtol=1e-6, atol=1e-8,
                            args=(u0.shape, saringan), **opsi)
            e = np.abs(sol.y[:, 0] - ref.ravel()).max()
            teks += f"   {e:.2e}" + (
                "" if ppg == "BDF" else f" ({sol.nfev:4d}) ")
        v = eksak_waktu(u0, t1 - t0)
        print(teks + f"  {np.abs(v - ref).max():.2e}")
w = np.sin(th)[:, None]
q = [np.sum(w * a) for a in (u0, sol.y.reshape(u0.shape), v)]
print(f"kalor, N = 64: saringan {q[1] / q[0] - 1:.0e}, "
      f"FFT {q[2] / q[0] - 1:.0e}")

# Mode m di setiap baris theta, dan titik grid di sekitar kutub
N = 32
th, ph = grid_bola(N, 2 * N)
c = np.abs(np.fft.rfft(titik_panas(th, ph, t0, np.pi / 4, 1.0), axis=1))
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2),
                        width_ratios=[1, 1.15])
a, b = grid_bola(12, 24)
s = np.linspace(0, 2 * np.pi, 200)
for k in range(1, 7):
    q = np.sin(k * np.pi / 12)
    axs[0].plot(q * np.cos(s), q * np.sin(s), color="0.75", lw=0.5)
for q in b - b[1] / 2:
    axs[0].plot([0, np.cos(q)], [0, np.sin(q)], color="0.75", lw=0.5)
for j in range(6):
    axs[0].plot(np.sin(a[j]) * np.cos(b), np.sin(a[j]) * np.sin(b), ".",
                ms=2.5, color="C3" if j == 0 else "k")
axs[0].set(aspect="equal", xlabel="$x$", ylabel="$y$",
           xticks=[-1, 0, 1], yticks=[-1, 0, 1])
pc = axs[1].pcolormesh(np.arange(N + 1), np.arange(N),
                       np.log10(np.maximum(c / c.max(), 1e-16)),
                       vmin=-16, vmax=0, shading="nearest",
                       rasterized=True)
axs[1].plot([1.5, 17, 17, 1.5], [-0.5, 15, 16, 31.5], "w--", lw=0.8)
axs[1].set(xlabel="mode $m$", ylabel="baris $j$", xlim=(-0.5, 32.5),
           ylim=(31.5, -0.5))
fig.colorbar(pc, ax=axs[1], label=r"$\log_{10}$ amplitudo")
fig.savefig("../gambar/bab23_difusi.pdf")
