import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_legendre, sph_harm_y, spherical_jn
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

def sinar(th, ph):
    """Matahari di arah +x; nol di sisi malam."""
    return np.maximum(np.sin(th)[:, None] * np.cos(ph), 0)

def tepi(t, bentuk, beta, om):
    """Data Robin -u_r = beta u - s, matahari bergerak ke arah phi."""
    th, ph = grid_bola(*bentuk[1:])
    return ("R", (beta, sinar(th, ph - om * t) / beta))

def f(t, y, bentuk, r, dr, V, beta, om):
    """u_t = lap u di bola pejal, disaring per kulit."""
    bc = (None, tepi(t, bentuk, beta, om))
    return saring_bola(lap_bola(y.reshape(bentuk), r, dr, bc),
                       V).ravel()

def koefisien_sinar(lmaks):
    """Koefisien harmonik bola s_lm dari sinar, m >= 0."""
    x, w = roots_legendre(120)
    p = np.arange(240) * np.pi / 120
    s = w[:, None] * sinar(np.arccos(x), p) * p[1]
    return {(l, m): np.sum(s * sph_harm_y(
                l, m, np.arccos(x)[:, None], p).conj())
            for l in range(lmaks + 1) for m in range(l + 1)}

def periodik(r, th, ph, beta, om, slm):
    """Solusi berulang ketika matahari berada di ph = 0."""
    u = 0.0
    for (l, m), s in slm.items():
        if abs(s) < 1e-12:
            continue
        k = np.sqrt(1j * m * om)          # lap u = u_t = -k^2 u
        if m * om == 0:
            q = r**l / (l + beta)
        else:
            q = spherical_jn(l, k * r) / (
                k * spherical_jn(l, k, derivative=True)
                + beta * spherical_jn(l, k))
        y = s * sph_harm_y(l, m, th[:, None], ph)
        u = u + (2 - (m == 0)) * (q[:, None, None] * y).real
    return u

def permukaan(u, sisi, dr):
    return (u[-1] + hantu(u[-1], sisi, dr)) / 2

beta, t1, data, slm = 1.0, 0.25, {}, koefisien_sinar(30)
print("matahari berputar, beta = 1, dari solusi berulang sampai "
      "t = 0.25")
print("galat maksimum (nfev)")
print("omega   N = 8             N = 12            N = 16"
      "            N = 24")
for om in (2.0, 20.0, 100.0):
    teks = f"{om:5.0f} "
    for N in (8, 12, 16, 24):
        r, dr = grid_sel(N, 0, 1)
        th, ph = grid_bola(N, 2 * N)
        V, bentuk = basis(N, 2 * N)[1], (N, N, 2 * N)
        y0 = saring_bola(periodik(r, th, ph, beta, om, slm), V)
        sol = solve_ivp(f, (0, t1), y0.ravel(), t_eval=[t1], rtol=1e-5,
                        atol=1e-7, args=(bentuk, r, dr, V, beta, om))
        u = sol.y.reshape(bentuk)
        e = np.abs(u - periodik(r, th, ph - om * t1, beta, om,
                                     slm)).max()
        teks += f"  {e:.2e} ({sol.nfev:4d})"
    print(teks)
    data[om] = u, permukaan(u, tepi(t1, bentuk, beta, om), dr)

print("suhu khatulistiwa: terpanas, terdingin, dan keterlambatan")
print("omega   simulasi N = 24            solusi berulang")
sudut = np.linspace(-np.pi, np.pi, 361)
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.1),
                        width_ratios=[1.25, 1])
for k, om in enumerate((0.0, 2.0, 20.0, 100.0)):
    garis = periodik(np.ones(1), np.array([np.pi / 2]), sudut, beta,
                     om, slm)[0, 0]
    axs[0].plot(np.degrees(sudut), garis, color=f"C{k}",
                label=rf"$\omega={om:g}$")
    if om == 0:
        continue
    v = data[om][1][N // 2 - 1:N // 2 + 1].mean(axis=0)
    lokal = (ph - om * t1 + np.pi) % (2 * np.pi) - np.pi
    axs[0].plot(np.degrees(lokal), v, ".", ms=3, color=f"C{k}")
    fase = [-np.degrees(np.angle(np.sum(a * np.exp(1j * b))))
            for a, b in ((v, lokal), (garis[:-1], sudut[:-1]))]
    print(f"{om:5.0f}   " + "      ".join(
        f"{a.max():.3f}  {a.min():.3f}  {b:6.1f}"
        for a, b in ((v, fase[0]), (garis, fase[1]))))
axs[0].set(xlabel="sudut dari titik di bawah matahari (derajat)",
           ylabel="$u$ di khatulistiwa", ylim=(0, 0.85),
           xticks=[-180, -90, 0, 90, 180])
axs[0].legend(loc="upper center", ncol=2, fontsize=7)
u = data[20.0][0]
v = (u[:, N // 2 - 1] + u[:, N // 2]) / 2
p, q = np.append(ph, 2 * np.pi) - 20.0 * t1, np.r_[0, r]
v = np.vstack([np.full(2 * N + 1, v[0].mean()), np.c_[v, v[:, 0]]])
x, y = np.outer(q, np.cos(p)), np.outer(q, np.sin(p))
pc = axs[1].pcolormesh(x, y, v, cmap="inferno", shading="gouraud",
                       rasterized=True)
axs[1].contour(x, y, v, 10, colors="w", linewidths=0.4)
axs[1].annotate("", (1.05, 0), (1.45, 0),
                arrowprops=dict(arrowstyle="->", lw=0.8))
axs[1].set(aspect="equal", xlim=(-1.05, 1.5), xticks=[-1, 0, 1],
           yticks=[-1, 0, 1], title=r"$\omega=20$")
fig.colorbar(pc, ax=axs[1], label="$u$")
fig.savefig("../gambar/bab23_putar.pdf")
