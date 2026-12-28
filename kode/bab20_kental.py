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

def f(t, w, n, h, nu, simbol, chi, eta, sigma):
    """Navier-Stokes dengan benda chi dan lapisan peredam sigma."""
    w = w.reshape(n)
    psi = psi_fft(w, simbol)
    px, py = grad2(psi, h, h)
    a, b = 1 + py, -px
    gx, gy = -chi * a / eta, -chi * b / eta       # gaya dari benda
    putar = grad2(gy, h, h)[0] - grad2(gx, h, h)[1]
    return (arakawa(psi, w, h) - grad2(w, h, h)[0] + nu * lap2(w, h, h)
            + putar - sigma * w).ravel()

def benda(X, Y, h):
    """Bagian luas setiap sel yang tertutup silinder diameter 1."""
    sub = ((np.arange(8) + 0.5) / 8 - 0.5) * h
    return np.mean([np.hypot(X + p, Y + q) < 0.5
                    for p in sub for q in sub], axis=0)

def aliran(n, lx, ly, re, eta, t_akhir):
    """Aliran melewati silinder; n sel per diameter, laju rata-rata 1."""
    h, bentuk = 1 / n, (lx * n, ly * n)
    x = (np.arange(lx * n) + 0.5) * h - lx / 4
    y = (np.arange(ly * n) + 0.5) * h - ly / 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    chi = benda(X, Y, h)
    tepi = 1 - abs(X - (0.75 * lx - 1.5)) / 1.5    # lapisan selebar 3
    sigma = 5 * np.clip(tepi, 0, None)
    w0 = np.exp(-((X - 1)**2 + (Y - 0.5)**2) / 0.1)
    w0 -= np.exp(-((X - 2)**2 + (Y - 0.5)**2) / 0.1)
    simbol = simbol5(*bentuk, h)
    t = np.linspace(0, t_akhir, 10 * t_akhir + 1)
    sol = solve_ivp(f, (0, t_akhir), w0.ravel(), method="RK45",
                    t_eval=t, rtol=1e-4, atol=1e-5,
                    args=(bentuk, h, 1 / re, simbol, chi, eta, sigma))
    c = []
    for w in sol.y.T:
        px, py = grad2(psi_fft(w.reshape(bentuk), simbol), h, h)
        c.append([np.sum(chi * (1 + py)), -np.sum(chi * px)])
    c = 2 * h**2 / eta * np.array(c)               # (seret, angkat)
    return X, Y, t, c, sol.y[:, -1].reshape(bentuk), sol.nfev

def strouhal(t, c):
    """Frekuensi dari lintasan nol ke atas pada paruh kedua."""
    s = c - c.mean()
    k = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    nol = t[k] - s[k] * (t[1] - t[0]) / (s[k + 1] - s[k])
    return (nol.size - 1) / (nol[-1] - nol[0])

print("silinder diameter 1; rata-rata dan amplitudo pada paruh kedua")
print(" Re   sel   kotak    eta   nfev    c_seret  c_angkat  Strouhal")
simpan = {}
for re, n, lx, ly, eta in ((40, 10, 16, 8, 0.02), (100, 10, 16, 8, 0.04),
                           (100, 10, 16, 8, 0.02), (100, 16, 16, 8, 0.02),
                           (100, 10, 24, 16, 0.02)):
    hasil = aliran(n, lx, ly, re, eta, 120)
    t, c, nfev = hasil[2], hasil[3], hasil[5]
    k = t >= 60
    angkat = np.abs(c[t >= 100, 1]).max()
    st = f"{strouhal(t[k], c[k, 1]):.4f}" if angkat > 0.05 else "  -"
    print(f"{re:3d}  {n:4d}  {lx} x {ly:2d}  {eta:.2f}  {nfev:5d}"
          f"   {c[k, 0].mean():6.3f}   {angkat:7.4f}   {st}")
    simpan[re, ly] = hasil
print(f"Strouhal terukur Re = 100: {-3.3265 / 100 + 0.1816 + 0.016:.4f}")

fig = plt.figure(figsize=(4.843, 4.3))
gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.5, 0.8])
for j, kunci in enumerate(((40, 8), (100, 8))):
    X, Y, t, c, w, nfev = simpan[kunci]
    ax = fig.add_subplot(gs[j])
    pc = ax.pcolormesh(X, Y, w, cmap="RdBu_r", vmin=-3, vmax=3,
                       shading="gouraud", rasterized=True)
    s = np.linspace(0, 2 * np.pi, 100)
    ax.fill(0.5 * np.cos(s), 0.5 * np.sin(s), color="0.4")
    ax.set(aspect="equal", xlim=(-2, 9), ylim=(-2, 2), ylabel="$y$",
           title=rf"$\mathrm{{Re}}={kunci[0]}$",
           xlabel="$x$" if j else "")
    fig.colorbar(pc, ax=ax, label=r"$\omega$", ticks=[-3, 0, 3])
ax = fig.add_subplot(gs[2])
for re, w in ((40, "C0"), (100, "C3")):
    t, c = simpan[re, 8][2:4]
    ax.plot(t, c[:, 1], color=w, lw=0.7, label=rf"$\mathrm{{Re}}={re}$")
ax.set(xlim=(0, 120), ylim=(-0.8, 1.3), xlabel="$t$",
       ylabel="gaya angkat")
ax.legend(loc="upper left", ncols=2)
fig.savefig("../gambar/bab20_kental.pdf")
