import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.integrate import cumulative_simpson, solve_ivp
import matplotlib.pyplot as plt

def grad2(u, dx, dy):
    """Gradien central difference 2D periodik: (u_x, u_y)."""
    gx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
    gy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)
    return gx, gy

def div2(qx, qy, dx, dy):
    """Divergensi central difference 2D periodik: d(qx)/dx + d(qy)/dy."""
    return ((np.roll(qx, -1, axis=0) - np.roll(qx, 1, axis=0)) / (2 * dx)
            + (np.roll(qy, -1, axis=1) - np.roll(qy, 1, axis=1))
            / (2 * dy))

def lap2(u, dx, dy):
    """Laplacian 5 titik 2D periodik."""
    return ((np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0))
            / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1))
            / dy**2)

def simbol5(nx, ny, h):
    """Simbol -lap2 pada susunan rfft2; entri (0, 0) diganti 1."""
    kx = 2 * np.pi * np.fft.fftfreq(nx, h)[:, None]
    ky = 2 * np.pi * np.fft.rfftfreq(ny, h)[None, :]
    s = 4 / h**2 * (np.sin(kx * h / 2)**2 + np.sin(ky * h / 2)**2)
    s[0, 0] = 1.0
    return s

def psi_fft(w, simbol):
    """Selesaikan -lap2(psi) = w dengan FFT; rata-rata psi nol."""
    wh = rfft2(w)
    wh[0, 0] = 0.0
    return irfft2(wh / simbol, s=w.shape)

def arakawa(p, w, h):
    """Jacobian Arakawa: rata-rata ketiga bentuk."""
    px, py = grad2(p, h, h)
    wx, wy = grad2(w, h, h)
    return (px * wy - py * wx
            + div2(p * wy - w * py, w * px - p * wx, h, h)) / 3

def f(t, y, shape, h, nu, simbol):
    """Navier-Stokes 2D: w_t = J(psi, w) + nu lap w."""
    w = y.reshape(shape)
    return (arakawa(psi_fft(w, simbol), w, h)
            + nu * lap2(w, h, h)).ravel()

def acak(N, k0, benih):
    """Vortisitas acak di pita |k| ~ k0, sama untuk setiap N."""
    rng = np.random.default_rng(benih)
    n = np.arange(-2 * k0, 2 * k0 + 1)
    kx, ky = np.meshgrid(n, n, indexing="ij")
    kk = np.hypot(kx, ky)
    amp = kk * np.exp(-((kk - k0) / 1.5)**2) * (kk < 2 * k0)
    c = amp * np.exp(2j * np.pi * rng.random(kk.shape))
    wh = np.zeros((N, N), complex)
    wh[kx, ky] = c                             # indeks negatif = FFT
    w = np.real(np.fft.ifft2(wh)) * N**2
    return w / np.sqrt(np.mean(w**2))

def neraca(w, h, simbol):
    """Energi, enstrofi, dan palinstrofi diskret."""
    beda = sum(np.sum((np.roll(w, -1, axis=s) - w)**2) for s in (0, 1))
    return (0.5 * h**2 * np.sum(psi_fft(w, simbol) * w),
            0.5 * h**2 * np.sum(w**2), 0.5 * beda)

def jalankan(N, nu, t_eval, k0=8, laju=1.0):
    """Turbulensi meluruh dari data acak dengan kecepatan rms laju."""
    h = 2 * np.pi / N
    s = simbol5(N, N, h)
    w0 = acak(N, k0, 7)
    w0 *= laju * np.sqrt(2 * np.pi**2 / neraca(w0, h, s)[0])
    sol = solve_ivp(f, (0, t_eval[-1]), w0.ravel(), method="RK45",
                    t_eval=t_eval, rtol=1e-5, atol=1e-5,
                    args=(w0.shape, h, nu, s))
    ws = sol.y.T.reshape(-1, N, N)
    return ws, np.array([neraca(w, h, s) for w in ws]).T, sol.nfev

def spektrum(w):
    """Energi per bilangan gelombang bulat |k|."""
    N = w.shape[0]
    k = np.fft.fftfreq(N, 1 / N)
    kk = np.hypot(k[:, None], k[None, :])
    wh = np.abs(np.fft.fft2(w) / N**2)**2
    kk[0, 0] = 1.0
    daya = 0.5 * wh / kk**2 * (2 * np.pi)**2
    kk[0, 0] = 0.0
    kotak = np.rint(kk).astype(int)
    return np.bincount(kotak.ravel(), daya.ravel())[:N // 2]

nu = 1e-3
t = np.linspace(0, 10, 401)
hasil = {}
print(f"turbulensi meluruh, nu = {nu}")
print("    N     t     energi    enstrofi  maks |w|  k_rata")
for N in (64, 128, 192):
    ws, (e, z, p), nfev = jalankan(N, nu, t)
    hasil[N] = ws, e, z, p
    for j in (0, 80, 200, 400):
        print(f"  {N:3d}  {t[j]:4.0f}  {e[j]:9.5f}  {z[j]:9.3f}"
              f"  {np.abs(ws[j]).max():8.2f}"
              f"  {np.sqrt(z[j] / e[j]):6.3f}")
    de = -2 * nu * cumulative_simpson(z, x=t, initial=0)
    dz = -2 * nu * cumulative_simpson(p, x=t, initial=0)
    ge = np.abs(e - e[0] - de).max() / e[0]
    gz = np.abs(z - z[0] - dz).max() / z[0]
    print(f"       neraca: energi {ge:.1e}, enstrofi {gz:.1e}, "
          f"nfev {nfev}")

ws, e, z, p = hasil[192]
k = np.arange(12, 41)
for j in (80, 400):
    m = np.polyfit(np.log(k), np.log(spektrum(ws[j])[k]), 1)[0]
    print(f"N = 192, t = {t[j]:.0f}: kemiringan spektrum, "
          f"12 <= k <= 40: {m:.2f}")

x = np.arange(192) * 2 * np.pi / 192
fig = plt.figure(figsize=(4.843, 3.5))
atas, bawah = fig.subfigures(2, 1, height_ratios=[1, 1.05])
axs = atas.subplots(1, 3)
for ax, j in zip(axs, (0, 80, 400)):
    pc = ax.pcolormesh(x, x, ws[j].T, cmap="RdBu_r", vmin=-12, vmax=12,
                       shading="nearest", rasterized=True)
    ax.set(aspect="equal", xticks=[], yticks=[], title=f"$t={t[j]:.0f}$")
atas.colorbar(pc, ax=axs, shrink=0.9, pad=0.01, label=r"$\omega$")
kiri, kanan = bawah.subplots(1, 2)
for N, g in ((64, ":"), (128, "--"), (192, "-")):
    kiri.plot(t, hasil[N][1] / hasil[N][1][0], "C0" + g,
              label=f"$N={N}$")
    kiri.plot(t, hasil[N][2] / hasil[N][2][0], "C3" + g)
kiri.text(6, 0.78, "energi", color="C0")
kiri.text(6, 0.33, "enstrofi", color="C3")
kiri.set(xlabel="$t$", ylim=(0, 2.1), title="terhadap nilai awal")
kiri.legend(loc="upper right")
for j, warna in ((0, "0.6"), (80, "C0"), (400, "C3")):
    s = spektrum(ws[j])
    kanan.loglog(np.arange(1, 96), s[1:], warna,
                 label=f"$t={t[j]:.0f}$")
k = np.array([12.0, 50.0])
kanan.loglog(k, 600 * k**-3.0, "k--", lw=0.7,
             label=r"$\kappa^{-3}$")
kanan.set(xlabel=r"$\kappa$", ylim=(1e-7, 1e6),
          title=r"spektrum energi $e_\kappa$")
kanan.legend(loc="upper right", ncol=2)
fig.savefig("../gambar/bab18_turbulensi.pdf")
