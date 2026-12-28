import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def uxx(u, dx):
    """Turunan kedua central difference, batas periodik."""
    return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

def f(t, y, dx, v, w_l, w_r):
    """u' = -i (h u) - w u; dua entri akhir = norma yang diserap."""
    u = y[:-2]
    du = -1j * (-0.5 * uxx(u, dx) + v * u) - (w_l + w_r) * u
    rho = np.abs(u)**2
    serap = 2 * dx * np.array([w_l @ rho, w_r @ rho])
    return np.concatenate([du, serap])

def tau_eksak(k, v0, a):
    """Koefisien transmisi penghalang v0 sech^2(x / a), 8 v0 a^2 > 1."""
    s = np.sinh(np.pi * k * a)**2
    return s / (s + np.cosh(0.5 * np.pi * np.sqrt(8 * v0 * a**2 - 1))**2)

def tau_paket(k0, sig, v0, a):
    """Rata-rata tau terhadap sebaran |phi(k)|^2 paket Gauss."""
    k = np.linspace(k0 - 6 / sig, k0 + 6 / sig, 2001)
    bobot = np.exp(-sig**2 * (k - k0)**2)
    return np.sum(bobot * tau_eksak(np.abs(k), v0, a)) / np.sum(bobot)

def jalankan(k0, N, v0, p, opsi):
    """Paket dari x0 menuju penghalang di x = 0; CAP di |x| > xc."""
    dx = p["L"] / N
    x = -p["L"] / 2 + np.arange(N) * dx
    v = v0 / np.cosh(x / p["a"])**2
    w = p["w0"] * np.clip((np.abs(x) - p["xc"]) / p["ell"], 0, None)**2
    w_l, w_r = np.where(x < 0, w, 0), np.where(x > 0, w, 0)
    sig = p["sig"]
    u0 = ((np.pi * sig**2)**-0.25 * np.exp(1j * k0 * x)
          * np.exp(-(x - p["x0"])**2 / (2 * sig**2)))
    y0 = np.concatenate([u0, [0, 0]])
    sol = solve_ivp(f, (0, p["t_akhir"]), y0, args=(dx, v, w_l, w_r),
                    **opsi)
    return x, dx, sol

p = dict(L=120.0, xc=40.0, ell=20.0, w0=2.0,     # CAP di |x| > 40
         a=0.5, sig=4.0, x0=-15.0, t_akhir=60.0)
v0, xc, sig, a = 2.0, p["xc"], p["sig"], p["a"]
opsi = dict(method="DOP853", rtol=1e-8, atol=1e-10)

print("uji CAP tanpa penghalang, x0 = 20: norma sisa di |x| < 40, t = 60")
for w0 in (0.5, 2.0):
    for k0 in (1.0, 2.5):
        x, dx, sol = jalankan(k0, 1200, 0.0, dict(p, x0=20.0, w0=w0),
                              opsi)
        u = sol.y[:-2, -1]
        sisa = dx * np.sum(np.abs(u[np.abs(x) < xc])**2)
        print(f"  w0 = {w0}, k0 = {k0}: {sisa:.1e}")

print(f"penghalang v0 = {v0}, a = {a}; paket sig = {sig}, dx = 0.1")
print("k0   e0     tau_num   r_num     tau+r     tau_paket  tau(k0)")
hasil = []
for k0 in (1.0, 1.5, 2.0, 2.5):
    x, dx, sol = jalankan(k0, 1200, v0, p, opsi)
    u = sol.y[:-2, -1]
    tau = sol.y[-1, -1].real + dx * np.sum(np.abs(u[x > 0])**2)
    r = sol.y[-2, -1].real + dx * np.sum(np.abs(u[x < 0])**2)
    tp = tau_paket(k0, sig, v0, a)
    hasil.append((k0, tau))
    print(f"{k0:.1f}  {0.5 * k0**2:5.3f}  {tau:.5f}   {r:.5f}   "
          f"{tau + r:.5f}   {tp:.5f}    {tau_eksak(k0, v0, a):.5f}")

for N, w0 in ((2400, 2.0), (1200, 0.5)):
    x, dx, sol = jalankan(2.5, N, v0, dict(p, w0=w0), opsi)
    u = sol.y[:-2, -1]
    tau = sol.y[-1, -1].real + dx * np.sum(np.abs(u[x > 0])**2)
    print(f"k0 = 2.5, N = {N}, w0 = {w0}: tau_num = {tau:.5f}")

t_eval = np.linspace(0, 30, 151)
x, dx, sol = jalankan(1.5, 2400, v0, p, dict(opsi, t_eval=t_eval))
fig, axs = plt.subplots(1, 2, figsize=(4.843, 2.2))
rho = np.abs(sol.y[:-2])**2
axs[0].pcolormesh(x, sol.t, rho.T, shading="auto", rasterized=True,
                  vmax=0.12)
for s in (-1, 1):
    axs[0].axvline(s * xc, color="w", lw=0.5, ls="--")
axs[0].set(xlabel="$x$", ylabel="$t$", xlim=(-60, 60))
kk = np.linspace(0.3, 3.2, 300)
axs[1].plot(kk, tau_eksak(kk, v0, a), "k", lw=0.8,
            label="$\\tau(k)$ eksak")
axs[1].plot(kk, [tau_paket(k, sig, v0, a) for k in kk], "C1--", lw=0.8,
            label="rata-rata paket")
axs[1].plot(*zip(*hasil), "o", ms=3, label="simulasi")
axs[1].axvline(np.sqrt(2 * v0), color="0.6", lw=0.5, ls=":")
axs[1].set(xlabel="$k_0$", ylabel="transmisi")
axs[1].legend(loc="lower right")
fig.savefig("../gambar/bab12_terobosan.pdf")
