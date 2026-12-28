import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.integrate import solve_ivp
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

def van_leer(a, b):
    """Limiter van Leer: rata-rata harmonik 2ab / (a + b) jika ab > 0."""
    ab = a * b
    return np.where(ab > 0, 2 * ab / np.where(ab > 0, a + b, 1.0), 0.0)

def fluks_upwind(u, c, axis, limiter):
    """Flux c u di sisi kanan/atas sel sepanjang axis, c di sisi itu."""
    um, up = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
    s = 0.0 * u if limiter is None else limiter(u - um, up - u)
    ul = u + 0.5 * s                           # dari sel i
    ur = np.roll(u - 0.5 * s, -1, axis=axis)   # dari sel i + 1
    return np.where(c > 0, c * ul, c * ur)

def div_flux2(qx, qy, dx, dy):
    """Beda flux 2D; qx[i,k] di (i+1/2, k), qy[i,k] di (i, k+1/2)."""
    return ((qx - np.roll(qx, 1, axis=0)) / dx
            + (qy - np.roll(qy, 1, axis=1)) / dy)

def kecepatan_sisi(psi, h):
    """a di (i+1/2, k) dan b di (i, k+1/2) dari psi di sudut sel."""
    ps = 0.5 * (psi + np.roll(psi, -1, axis=0))
    ps = 0.5 * (ps + np.roll(ps, -1, axis=1))  # psi (i+1/2, k+1/2)
    return ((ps - np.roll(ps, 1, axis=1)) / h,
            -(ps - np.roll(ps, 1, axis=0)) / h)

def f_upwind(t, y, shape, h, nu, simbol):
    """Seperti f, tetapi adveksi memakai flux upwind van Leer."""
    w = y.reshape(shape)
    a, b = kecepatan_sisi(psi_fft(w, simbol), h)
    qx = fluks_upwind(w, a, 0, van_leer)
    qy = fluks_upwind(w, b, 1, van_leer)
    return (-div_flux2(qx, qy, h, h) + nu * lap2(w, h, h)).ravel()

def lapisan(N, rho, eps, n):
    """Dua lapisan geser tanh pada [0, 1)^2 dengan gangguan mode n."""
    h = 1.0 / N
    x = np.arange(N) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    dasar = rho * (np.cosh(rho * (Y - 0.75))**-2.0
                   - np.cosh(rho * (Y - 0.25))**-2.0)
    w = dasar + 2 * np.pi * n * eps * np.cos(2 * np.pi * n * X)
    return X, Y, h, dasar - dasar.mean(), w - w.mean()

def laju_linier(w0, h, nu, n):
    """Laju tumbuh terbesar mode exp(2 pi i n x) di atas aliran w0(y)."""
    N = w0.size
    s1 = (4 / h**2 * (np.sin(np.pi * n * h)**2
                      + np.sin(np.pi * np.fft.fftfreq(N))**2))
    e = np.exp(2j * np.pi * n * np.arange(3) * h)[:, None]
    dasar = np.tile(w0, (3, 1))
    s0 = 4 / h**2 * np.sin(np.pi * np.fft.fftfreq(N))**2
    s0[0] = 1.0
    psi0 = np.tile(np.real(np.fft.ifft(np.fft.fft(w0) / s0)), (3, 1))
    A = np.zeros((N, N), complex)
    for k in range(N):
        satuan = np.zeros(N)
        satuan[k] = 1.0
        w = e * satuan
        p = e * np.fft.ifft(np.fft.fft(satuan) / s1)
        r = (arakawa(psi0, w, h) + arakawa(p, dasar, h)
             + nu * lap2(w, h, h))
        A[:, k] = r[1] / e[1]                  # baris tengah saja
    return np.linalg.eigvals(A).real.max()

def jalankan(rhs, w0, h, nu, t_eval, rtol=1e-5):
    """Integrasikan sampai t_eval[-1]; kembalikan (t, x, y) dan nfev."""
    s = simbol5(*w0.shape, h)
    sol = solve_ivp(rhs, (0, t_eval[-1]), w0.ravel(), method="RK45",
                    t_eval=t_eval, rtol=rtol, atol=rtol * 1e-2,
                    args=(w0.shape, h, nu, s))
    return sol.y.T.reshape(-1, *w0.shape), sol.nfev

print("laju tumbuh linier lambda / rho, mode n = 2, nu = 0, N = 256")
print("  alpha = 4 pi / rho   lambda / rho")
kurva = []
for alfa in (0.2, 0.3, 0.4, 0.4446, 0.5, 0.6, 0.7, 0.8, 0.9):
    rho = 4 * np.pi / alfa
    X, Y, h, dasar, w = lapisan(256, rho, 0.0, 2)
    kurva.append((alfa, laju_linier(dasar[0], h, 0.0, 2) / rho))
    if alfa in (0.2, 0.4446, 0.7):
        print(f"  {alfa:18.4f}   {kurva[-1][1]:.4f}")

N, rho = 128, 4 * np.pi / 0.4446
X, Y, h, dasar, w = lapisan(N, rho, 1e-7, 2)
t = np.linspace(0, 2.5, 51)
ws, nfev = jalankan(f, w, h, 0.0, t, rtol=1e-9)
amp = np.abs(np.fft.fft(ws, axis=1)[:, 2]).max(axis=1) / N
pilih = (t >= 1.5) & (t <= 2.5)
ukur = np.polyfit(t[pilih], np.log(amp[pilih]), 1)[0]
teori = laju_linier(dasar[0], h, 0.0, 2)
print(f"simulasi N = {N}: laju {ukur:.4f}, nilai eigen {teori:.4f}")

rho, nu, eps = 20.0, 5e-4, 0.05
print(f"penggulungan, rho = {rho:.0f}, nu = {nu}, t = 1")
print("  skema      N   |w_N - w_2N| L1   maks |w|   enstrofi  nfev")
hasil = {}
for nama, rhs in (("arakawa", f), ("van Leer", f_upwind)):
    for N in (32, 64, 128, 256):
        X, Y, h, dasar, w = lapisan(N, rho, eps, 1)
        ws, nfev = jalankan(rhs, w, h, nu, [0.0, 0.5, 0.8, 1.0, 1.2])
        hasil[nama, N] = ws, nfev
    for N in (32, 64, 128, 256):
        ws, nfev = hasil[nama, N]
        v = ws[3]
        beda = ""
        if N < 256:
            halus = hasil[nama, 2 * N][0][3]
            beda = f"{np.abs(v - halus[::2, ::2]).mean():.3e}"
        print(f"  {nama:8s} {N:3d}   {beda:>16s}   {np.abs(v).max():8.2f}"
              f"   {0.5 * np.mean(v**2):8.2f}  {nfev:4d}")
acuan = hasil["arakawa", 256][0][3]
v = hasil["van Leer", 256][0][3]
print(f"van Leer - arakawa, N = 256: L1 {np.abs(v - acuan).mean():.3e}")

rho, nu = 100.0, 1e-4
print(f"lapisan tipis, rho = {rho:.0f}, nu = {nu}, t = 1")
tipis = {}
for nama, rhs, N in (("arakawa", f, 64), ("van Leer", f_upwind, 64),
                     ("arakawa", f, 256)):
    X, Y, h, dasar, w = lapisan(N, rho, eps, 1)
    ws, nfev = jalankan(rhs, w, h, nu, [0.0, 1.0])
    tipis[nama, N] = ws[-1]
    print(f"  {nama:8s} N = {N:3d}: w awal [{w.min():7.1f}, "
          f"{w.max():6.1f}], t = 1 [{ws[-1].min():7.1f}, "
          f"{ws[-1].max():6.1f}]")

fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.55))
ws = hasil["arakawa", 256][0]
x = np.arange(256) / 256
for ax, v, judul in zip(axs, ws[[0, 2, 3, 4]], (0, 0.8, 1.0, 1.2)):
    pc = ax.pcolormesh(x, x, v.T, cmap="RdBu_r", vmin=-30, vmax=30,
                       shading="nearest", rasterized=True)
    ax.set(aspect="equal", xticks=[], yticks=[], title=f"$t={judul}$")
fig.colorbar(pc, ax=axs, shrink=0.8, pad=0.01, label=r"$\omega$")
fig.savefig("../gambar/bab18_geser.pdf")

fig, axs = plt.subplots(1, 4, figsize=(4.843, 1.6),
                        width_ratios=[1.25, 1, 1, 1])
axs[0].plot(*np.array(kurva).T, "o-", ms=2.5)
axs[0].plot(0.4446, 0.1897, "k+", ms=8)
axs[0].set(xlabel=r"$\alpha$", title=r"$\lambda/\varrho$",
           ylim=(0, 0.22))
for ax, ((nama, N), v) in zip(axs[1:], tipis.items()):
    x = np.arange(N) / N
    ax.pcolormesh(x, x, v.T, cmap="RdBu_r", vmin=-70, vmax=70,
                  shading="nearest", rasterized=True)
    ax.set(aspect="equal", xticks=[], yticks=[],
           title=f"{nama}, $N={N}$")
fig.savefig("../gambar/bab18_geser_uji.pdf")
