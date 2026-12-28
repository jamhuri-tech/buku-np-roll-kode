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

def pusat_awal(d, n, geser):
    """Titik pusat (x, y) dan sirkulasi n pasang vorteks, jarak 1."""
    x = np.concatenate([np.arange(n) + 0.25, np.arange(n) + 0.75])
    y = np.concatenate([np.full(n, 1.5 - d / 2), np.full(n, 1.5 + d / 2)])
    g = np.concatenate([np.ones(n), -np.ones(n)])
    rng = np.random.default_rng(4)
    acak = rng.uniform(-geser, geser, (2, 2 * n))
    return x + acak[0], y + acak[1], g

def vortisitas(X, Y, x, y, g, s0, lx, ly):
    """Jumlah vorteks Gauss; jarak dibungkus ke kotak periodik."""
    w = np.zeros_like(X)
    for xj, yj, gj in zip(x, y, g):
        dx = (X - xj + lx / 2) % lx - lx / 2
        dy = (Y - yj + ly / 2) % ly - ly / 2
        w += (gj / (2 * np.pi * s0**2)
              * np.exp(-(dx**2 + dy**2) / (2 * s0**2)))
    return w - w.mean()

def f_titik(t, y, g, lx, ly):
    """Vorteks titik, periodik dalam x; kecepatan rata-rata kotak nol."""
    n = g.size
    z = y[:n] + 1j * y[n:]
    beda = z[:, None] - z[None, :] + np.eye(n)
    kot = 1 / np.tan(np.pi * beda / lx) * (1 - np.eye(n))
    v = (kot @ g) / (2j * lx)                  # a - i b
    a = v.real - np.sum(g * y[n:]) / (lx * ly)
    return np.concatenate([a, -v.imag])

def lacak(ws, X, Y, x, y, g, lx, ly, jari=0.4):
    """Ikuti pusat tiap vorteks: titik berat tanda yang sama."""
    jejak = [np.concatenate([x, y])]
    x, y = x.copy(), y.copy()
    for w in ws[1:]:
        for ulang in range(6):
            for j in range(g.size):
                dx = (X - x[j] + lx / 2) % lx - lx / 2
                dy = (Y - y[j] + ly / 2) % ly - ly / 2
                bobot = np.maximum(g[j] * w, 0) * (np.hypot(dx, dy)
                                                   < jari)
                x[j] += np.sum(bobot * dx) / np.sum(bobot)
                y[j] += np.sum(bobot * dy) / np.sum(bobot)
        jejak.append(np.concatenate([x, y]))
    return np.array(jejak)

def simulasi(d, per, geser, t_eval, nu=1e-5, s0=0.07, lx=2, ly=3):
    """Jalan vorteks pada grid per titik per satuan panjang."""
    h = 1.0 / per
    X, Y = np.meshgrid(np.arange(lx * per) * h, np.arange(ly * per) * h,
                       indexing="ij")
    x, y, g = pusat_awal(d, lx, geser)
    w0 = vortisitas(X, Y, x, y, g, s0, lx, ly)
    sol = solve_ivp(f, (0, t_eval[-1]), w0.ravel(), method="RK45",
                    t_eval=t_eval, rtol=1e-6, atol=1e-6,
                    args=(X.shape, h, nu, simbol5(*X.shape, h)))
    ws = sol.y.T.reshape(-1, *X.shape)
    titik = solve_ivp(f_titik, (0, t_eval[-1]), np.concatenate([x, y]),
                      method="DOP853", t_eval=t_eval, rtol=1e-9,
                      atol=1e-11, args=(g, lx, ly))
    return X, Y, ws, lacak(ws, X, Y, x, y, g, lx, ly), titik.y.T

def simpangan(p, x, y):
    """Simpangan rms pusat p(t) dari jalan teratur (x, y)."""
    n = x.size
    qx, qy = p[:, :n] - x, p[:, n:] - y
    qx = qx - qx.mean(axis=1, keepdims=True)   # buang geseran bersama
    qy = qy - qy.mean(axis=1, keepdims=True)
    return np.sqrt(np.mean(np.hstack([qx, qy])**2, axis=1))

def laju_geser(d, ly):
    """Laju teori jalan vorteks, sirkulasi 1 dan jarak 1."""
    return -0.5 * np.tanh(np.pi * d) + d / ly

print("laju geser jalan vorteks, h = 1/64: terukur dan teori")
print("    d     s0=0.10   s0=0.07   s0=0.05    teori")
t = np.linspace(0, 2, 9)
laju = lambda jejak: np.polyfit(t, jejak[:, :4].mean(axis=1), 1)[0]
for d in (0.2, 0.2806, 0.4):
    c = [laju(simulasi(d, 64, 0.0, t, s0=s0)[3])
         for s0 in (0.10, 0.07, 0.05)]
    print(f"  {d:.4f}  " + "  ".join(f"{v:8.5f}" for v in c)
          + f"  {laju_geser(d, 3):8.5f}")
c = [laju(simulasi(0.2806, per, 0.0, t, s0=0.07)[3])
     for per in (16, 32, 64)]
print("d = 0.2806, s0 = 0.07, h = 1/16, 1/32, 1/64: "
      + "  ".join(f"{v:.5f}" for v in c))

print("gangguan awal 0.01: simpangan rms dari jalan yang teratur")
print("   d       t    PDP       vorteks titik")
t = np.linspace(0, 8, 33)
gambar = {}
for d in (0.2806, 0.6):
    X, Y, ws, jejak, titik = simulasi(d, 64, 0.01, t)
    x, y, g = pusat_awal(d, 2, 0.0)
    s1, s2 = (simpangan(p, x, y) for p in (jejak, titik))
    for j in (0, 8, 16, 24, 32):
        print(f"  {d:.4f}  {t[j]:4.1f}  {s1[j]:8.4f}  {s2[j]:8.4f}")
    gambar[d] = X, Y, ws, s1, s2

fig = plt.figure(figsize=(4.843, 2.7))
axs = fig.subplot_mosaic([["a", "b", "g"], ["c", "d", "g"]],
                         width_ratios=[1, 1, 1])
for (d, (X, Y, ws, s1, s2)), nama in zip(gambar.items(), ("ab", "cd")):
    for huruf, j in zip(nama, (0, 32)):
        ax = axs[huruf]
        ax.pcolormesh(X, Y, ws[j], cmap="RdBu_r", vmin=-20, vmax=20,
                      shading="nearest", rasterized=True)
        ax.set(aspect="equal", ylim=(0.7, 2.3), xticks=[], yticks=[],
               title=f"$d={d:.2f}$, $t={t[j]:.0f}$")
for d, warna in ((0.2806, "C0"), (0.6, "C3")):
    axs["g"].semilogy(t, gambar[d][3], warna, label=f"$d={d:.2f}$")
    axs["g"].semilogy(t, gambar[d][4], "k:", lw=0.9)
axs["g"].set(xlabel="$t$", title="simpangan rms", ylim=(4e-3, 3))
axs["g"].legend(loc="upper left")
fig.savefig("../gambar/bab18_jalan.pdf")
