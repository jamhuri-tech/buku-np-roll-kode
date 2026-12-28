import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
import matplotlib.pyplot as plt

def div_flux2(qx, qy, dx, dy):
    """Beda flux 2D; qx[i,k] di (i+1/2, k), qy[i,k] di (i, k+1/2)."""
    return ((qx - np.roll(qx, 1, axis=0)) / dx
            + (qy - np.roll(qy, 1, axis=1)) / dy)

def fluks(eta, ax, ay, h):
    """q = -g d grad(eta) di sisi sel; dinding di kedua ujung x."""
    qx = -ax * (np.roll(eta, -1, axis=0) - eta) / h
    qy = -ay * (np.roll(eta, -1, axis=1) - eta) / h
    qx[-1] = 0.0                       # sisi kanan dan (lewat roll) kiri
    return qx, qy

def f(t, y, shape, h, ax, ay):
    """eta_t = v, v_t = div(g d grad eta); y periodik."""
    eta, v = y.reshape(2, *shape)
    return np.concatenate([
        v.ravel(), -div_flux2(*fluks(eta, ax, ay, h), h, h).ravel()])

def energi(eta, v, h, ax, ay):
    """h^2 sum(v^2 / 2 + |q|^2 / (2 g d)), kekal tepat."""
    qx, qy = fluks(eta, ax, ay, h)
    return 0.5 * h**2 * np.sum(v**2 + qx**2 / ax + qy**2 / ay)

def dasar(x, y, gunung):
    """Kedalaman d (km): samudra 4, paparan 0.25, gunung laut."""
    s = np.clip((x - 400) / 400, 0, 1)
    c = np.sqrt(g * 4.0) + (np.sqrt(g * 0.25) - np.sqrt(g * 4.0)) \
        * s**3 * (10 - 15 * s + 6 * s**2)      # c = sqrt(g d) mulus
    r2 = (x - 300)**2 + (y - 300)**2
    return c**2 / g - gunung * np.exp(-r2 / (2 * 50.0**2))

def jalankan(h, n_y, s0, gunung, t_eval, x0=120.0):
    """Pulsa Gauss lebar s0 (km) bergerak ke kanan dari x0."""
    x = (np.arange(round(1000 / h)) + 0.5) * h
    y = (np.arange(n_y) + 0.5) * h
    X, Y = np.meshgrid(x, y, indexing="ij")
    ax = g * dasar(X + h / 2, Y, gunung)
    ay = g * dasar(X, Y + h / 2, gunung)
    eta = np.exp(-(X - x0)**2 / (2 * s0**2))
    v = np.sqrt(g * 4.0) * (X - x0) / s0**2 * eta      # -c eta_x
    sol = solve_ivp(f, (0, t_eval[-1]),
                    np.concatenate([eta.ravel(), v.ravel()]),
                    method="DOP853", rtol=1e-7, atol=1e-9,
                    t_eval=t_eval, args=(X.shape, h, ax, ay))
    w = sol.y.T.reshape(-1, 2, *X.shape)
    e = [energi(eta, v, h, ax, ay), energi(*w[-1], h, ax, ay)]
    return X, Y, w[:, 0], abs(e[1] / e[0] - 1), sol.nfev

g = 9.81e-3                                    # km / s^2
xx = np.linspace(120, 1000, 8801)
tempuh = cumulative_simpson(1 / np.sqrt(g * dasar(xx, 0, 0)), x=xx,
                            initial=0)
t1 = np.interp(900, xx, tempuh)                # tiba di x = 900 km
print(f"tanpa gunung: waktu tempuh 120 -> 900 km = {t1:.1f} s, "
      "faktor Green 2")
print("   s0   h (km)  puncak    x puncak   de/e      nfev")
for s0 in (40.0, 20.0, 10.0):
    for h in (s0 / 10, s0 / 20, s0 / 40):
        X, Y, eta, de, nfev = jalankan(h, 3, s0, 0.0, [0, t1])
        p = eta[-1][:, 0]
        i = np.argmax(p)
        d1, d2 = p[i + 1] - p[i - 1], p[i + 1] - 2 * p[i] + p[i - 1]
        print(f"  {s0:4.0f}   {h:4.2f}   "
              f"{p[i] - d1**2 / (8 * d2):.5f}   "
              f"{X[i, 0] - h * d1 / (2 * d2):7.3f}   {de:.0e}  "
              f"{nfev:5d}")

t_eval = np.linspace(0, 3000, 121)
print("gunung laut (puncak 1.5 km di bawah muka laut), s0 = 25 km")
print("  h (km)  amplitudo maks, x < 600  letak (x, y)    de/e     "
      "nfev")
for h in (8.0, 4.0, 2.0):
    X, Y, eta, de, nfev = jalankan(h, round(600 / h), 25.0, 2.5,
                                   t_eval)
    maks = eta.max(axis=0)
    fokus = np.where((X > 300) & (X < 600), maks, 0)
    i, k = np.unravel_index(np.argmax(fokus), fokus.shape)
    print(f"  {h:3.0f}     {fokus[i, k]:.4f}                  "
          f"({X[i, k]:.0f}, {Y[i, k]:.0f})      {de:.0e}  {nfev:5d}")

fig, axs = plt.subplots(2, 2, figsize=(4.843, 3.3), sharex=True,
                        sharey=True)
panel = [(dasar(X, Y, 2.5), "Blues", 0, 4, "kedalaman $d$ (km)"),
         (eta[48], "RdBu_r", -1.5, 1.5, "$t=1200$ s"),
         (eta[96], "RdBu_r", -1.5, 1.5, "$t=2400$ s"),
         (maks, "magma", 0, 2, "amplitudo maksimum")]
for ax, (z, peta, bawah, atas, judul) in zip(axs.flat, panel):
    pc = ax.pcolormesh(X, Y, z, cmap=peta, vmin=bawah, vmax=atas,
                       shading="nearest", rasterized=True)
    ax.set(aspect="equal", title=judul)
    fig.colorbar(pc, ax=ax, shrink=0.75, pad=0.02)
for ax in axs[1]:
    ax.set_xlabel("$x$ (km)")
for ax in axs[:, 0]:
    ax.set_ylabel("$y$ (km)")
fig.savefig("../gambar/bab17_tsunami.pdf")
