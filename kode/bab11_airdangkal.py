import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def kecepatan(w, eps=1e-8):
    """u = m / h, dan u = 0 di sel kering (h < eps)."""
    h, m = w
    basah = h > eps
    return np.where(basah, m / np.where(basah, h, 1.0), 0.0)

def flux_air(w, g):
    """Flux q(w) air dangkal; w = [h, m], m = h u."""
    h, m = w
    return np.array([m, m * kecepatan(w) + 0.5 * g * h**2])

def rusanov(wl, wr, g):
    """Flux Rusanov sistem: alpha = max(|u| + sqrt(g h)) di sisi sel."""
    a_l = np.abs(kecepatan(wl)) + np.sqrt(g * np.maximum(wl[0], 0))
    a_r = np.abs(kecepatan(wr)) + np.sqrt(g * np.maximum(wr[0], 0))
    alpha = np.maximum(a_l, a_r)
    return 0.5 * (flux_air(wl, g) + flux_air(wr, g)) - 0.5 * alpha * (
        wr - wl)

def minmod(a, b):
    """Limiter minmod: kemiringan terkecil jika tandanya sama."""
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a),
                                                        np.abs(b))

def f(t, y, dx, g, orde):
    """Air dangkal konservatif; kedua ujung transmissive."""
    w = y.reshape(2, -1)
    wm = np.roll(w, 1, axis=1)
    wp = np.roll(w, -1, axis=1)
    wm[:, 0] = w[:, 0]                 # sel bayangan kiri = sel 0
    wp[:, -1] = w[:, -1]               # sel bayangan kanan = sel N-1
    if orde == 1:
        wl, wr = w, wp                 # nilai di sisi x_{j+1/2}
    else:
        s = minmod(w - wm, wp - w)
        wl = w + 0.5 * s
        sp = np.roll(s, -1, axis=1)
        sp[:, -1] = 0.0                # kemiringan sel bayangan kanan
        wr = wp - 0.5 * sp
    qh = rusanov(wl, wr, g)            # qh[:, j] = q_{j+1/2}
    qm = np.roll(qh, 1, axis=1)
    qm[:, 0] = flux_air(w[:, :1], g)[:, 0]    # q_{-1/2} = q(w_0)
    return (-(qh - qm) / dx).ravel()

def stoker(x, t, hl, hr, g, x0):
    """Solusi eksak dam break di atas air diam setinggi hr > 0."""
    cl = np.sqrt(g * hl)
    def selisih(hm):                   # u_m dari fan = u_m dari kejut
        u_fan = 2 * (cl - np.sqrt(g * hm))
        u_kejut = (hm - hr) * np.sqrt(0.5 * g * (1 / hm + 1 / hr))
        return u_fan - u_kejut
    hm = brentq(selisih, hr, hl)
    um = 2 * (cl - np.sqrt(g * hm))
    s = hm * um / (hm - hr)            # kecepatan kejut (RH massa)
    z = (x - x0) / t
    ekor = um - np.sqrt(g * hm)        # ujung kanan fan
    h = np.where(z < -cl, hl,
                 np.where(z < ekor, (2 * cl - z)**2 / (9 * g),
                          np.where(z < s, hm, hr)))
    u = np.where(z < -cl, 0.0, np.where(z < ekor, 2 * (cl + z) / 3,
                                        np.where(z < s, um, 0.0)))
    return h, u, hm, um, s

def ritter(x, t, hl, g, x0):
    """Solusi eksak dam break di atas dasar kering (hr = 0)."""
    cl = np.sqrt(g * hl)
    z = np.clip((x - x0) / t, -cl, 2 * cl)
    h = np.where(x - x0 < 2 * cl * t, (2 * cl - z)**2 / (9 * g), 0.0)
    u = np.where(h > 0, 2 * (cl + z) / 3, 0.0)
    return h, u

def jalankan(N, hr, t_akhir, orde):
    """Sel x_j = (j + 1/2) dx; bendungan di x0; air diam."""
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    w0 = np.array([np.where(x < x0, hl, hr), np.zeros(N)])
    sol = solve_ivp(f, (0, t_akhir), w0.ravel(), t_eval=[t_akhir],
                    args=(dx, g, orde), **opsi)
    h, m = sol.y[:, -1].reshape(2, -1)
    dmassa = dx * (h.sum() - w0[0].sum())
    return x, dx, h, kecepatan(np.array([h, m])), dmassa, sol.nfev

g, L, x0, hl, hr = 9.81, 50.0, 25.0, 2.0, 1.0
opsi = dict(method="RK45", rtol=1e-7, atol=1e-10)
_, _, hm, um, s = stoker(np.zeros(1), 1.0, hl, hr, g, x0)
print(f"Stoker: h_m = {hm:.5f}, u_m = {um:.5f}, kejut s = {s:.5f}")
print("     N  orde  L1(h)     L1(u)    posisi kejut  dmassa    nfev")
simpan = {}
for N in (200, 400, 800):
    for orde in (1, 2):
        x, dx, h, u, dm, nfev = jalankan(N, hr, 3.0, orde)
        h_e, u_e = stoker(x, 3.0, hl, hr, g, x0)[:2]
        aras = 0.5 * (hm + hr)
        j = np.nonzero(h > aras)[0][-1]
        xs = x[j] + (h[j] - aras) / (h[j] - h[j + 1]) * dx
        print(f"  {N:4d}   {orde}   {dx * np.abs(h - h_e).sum():.2e}  "
              f"{dx * np.abs(u - u_e).sum():.2e}   {xs:.4f}   "
              f"{dm:8.1e}  {nfev:5d}")
        simpan["stoker", N, orde] = (x, h, u)
print(f"  teori posisi kejut x0 + s t = {x0 + s * 3.0:.4f}")

print("Ritter (dasar kering), t = 2: muka air teori",
      f"x0 + 2 c_l t = {x0 + 2 * np.sqrt(g * hl) * 2:.4f}")
print("     N  orde  L1(h)     muka (h > 1e-3)  sel h < 0   nfev")
for N in (200, 400, 800):
    for orde in (1, 2):
        x, dx, h, u, dm, nfev = jalankan(N, 0.0, 2.0, orde)
        h_e = ritter(x, 2.0, hl, g, x0)[0]
        muka = x[np.nonzero(h > 1e-3)[0][-1]]
        print(f"  {N:4d}   {orde}   {dx * np.abs(h - h_e).sum():.2e}    "
              f"{muka:.4f}       {np.sum(h < -1e-12):3d}     {nfev:5d}")
        simpan["ritter", N, orde] = (x, h, u)

fig, axs = plt.subplots(2, 2, figsize=(4.843, 3.5), sharex=True)
xe = np.linspace(0, L, 4001)
eks = {"stoker": stoker(xe, 3.0, hl, hr, g, x0)[:2],
       "ritter": ritter(xe, 2.0, hl, g, x0)}
for kol, nama in enumerate(("stoker", "ritter")):
    for bar in range(2):
        ax = axs[bar, kol]
        ax.plot(xe, eks[nama][bar], "k", lw=0.6, label="eksak")
        for orde in (1, 2):
            x, h, u = simpan[nama, 200, orde]
            ax.plot(x, (h, u)[bar], lw=0.8, color=f"C{orde - 1}",
                    label=f"orde {orde}, $N=200$")
    axs[1, kol].set(xlabel="$x$ (m)", xlim=(5, L))
axs[0, 0].set(ylabel="$h$ (m)", title="Stoker, $t=3$ s")
axs[0, 1].set(title="Ritter, $t=2$ s")
axs[1, 0].set(ylabel="$u$ (m/s)")
axs[0, 1].legend(loc="upper right", handlelength=1.2)
fig.savefig("../gambar/bab11_airdangkal.pdf")
