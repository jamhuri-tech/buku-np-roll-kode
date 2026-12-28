import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import matplotlib.pyplot as plt

def koef_sisi(k, rerata):
    """k di sisi sel: (k_{j-1/2}, k_{j+1/2}); sisi luar = k sel."""
    kn = np.roll(k, -1)
    if rerata == "harmonik":
        kp = 2 * k * kn / (k + kn)
    else:
        kp = 0.5 * (k + kn)
    kp[-1] = k[-1]                # sisi x = L
    km = np.roll(kp, 1)
    km[0] = k[0]                  # sisi x = 0
    return km, kp

def f(t, u, dx, km, kp, g0, gL):
    """u_t = (k u_x)_x, Dirichlet pada grid sel, flux di sisi sel."""
    um = np.roll(u, 1)
    up = np.roll(u, -1)
    um[0] = 2 * g0 - u[0]
    up[-1] = 2 * gL - u[-1]
    q_kiri = -km * (u - um) / dx
    q_kanan = -kp * (up - u) / dx
    return -(q_kanan - q_kiri) / dx

# Tembaga (k1) di 0 < x < a, baja (k2) di a < x < L; rho c = 1
L, a, k1, k2, g0, gL = 1.0, 0.4, 1.0, 0.125, 1.0, 0.0
b = L - a
q_tunak = (g0 - gL) / (a / k1 + b / k2)             # flux tunak

def u_tunak(x):
    """Dua garis lurus; kemiringan berbanding terbalik dengan k."""
    return np.where(x < a, g0 - q_tunak * x / k1,
                    gL + q_tunak * (L - x) / k2)

def bentuk(x, p):
    """Fungsi eigen: sin di kiri, sin dari kanan; kontinu di a."""
    w1, w2 = p / np.sqrt(k1), p / np.sqrt(k2)
    gam = np.sin(w1 * a) / np.sin(w2 * b)
    return np.where(x < a, np.sin(w1 * x), gam * np.sin(w2 * (L - x)))

def syarat(p):
    """Kontinuitas flux k psi' di x = a (tanpa kutub)."""
    w1, w2 = p / np.sqrt(k1), p / np.sqrt(k2)
    return (np.sqrt(k1) * np.cos(w1 * a) * np.sin(w2 * b)
            + np.sqrt(k2) * np.sin(w1 * a) * np.cos(w2 * b))

pp = np.linspace(1e-3, 300, 300001)
gp = syarat(pp)
akar = [brentq(syarat, pp[i], pp[i + 1])
        for i in np.nonzero(gp[:-1] * gp[1:] < 0)[0]]
koef = []
for p in akar:
    atas = quad(lambda s: -u_tunak(s) * bentuk(s, p), 0, L,
                points=[a], limit=400)[0]
    bawah = quad(lambda s: bentuk(s, p)**2, 0, L, points=[a],
                 limit=400)[0]
    koef.append(atas / bawah)
print(f"{len(akar)} mode; tiga laju terkecil mu = p^2:",
      np.round(np.array(akar[:3])**2, 5))

def eksak(x, t):
    """u = u_tunak + sum c_n psi_n(x) exp(-mu_n t)."""
    w = sum(c * bentuk(x, p) * np.exp(-p**2 * t)
            for c, p in zip(koef, akar))
    return u_tunak(x) + w

t_eval = [0.02, 0.1, 0.5, 4.0]
print("galat maks pada t =", t_eval)
galat = {"harmonik": [], "aritmetik": []}
daftar_N = [50, 100, 200, 400]
for N in daftar_N:
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    k = np.where(x < a, k1, k2)
    for rerata in galat:
        km, kp = koef_sisi(k, rerata)
        sol = solve_ivp(f, (0, 4), np.zeros(N), method="BDF",
                        t_eval=t_eval, rtol=1e-10, atol=1e-13,
                        args=(dx, km, kp, g0, gL))
        e = [np.abs(sol.y[:, i] - eksak(x, t)).max()
             for i, t in enumerate(t_eval)]
        galat[rerata].append(e)
        if N == 100 and rerata == "harmonik":
            simpan = (x, sol)
        print(f"  N = {N:3d}, {rerata:9s}: " +
              "  ".join(f"{v:.2e}" for v in e))
for rerata, g in galat.items():
    g = np.array(g)[:, 1]
    print(f"orde {rerata:9s} (t = 0.1):",
          np.round(np.log2(g[:-1] / g[1:]), 2))

x, sol = simpan
fig, (ax1, ax2) = plt.subplots(1, 2, width_ratios=[1.3, 1])
ax1.axvspan(0, a, color="C1", alpha=0.12, lw=0)
ax1.axvspan(a, L, color="0.5", alpha=0.12, lw=0)
xh = np.linspace(0, L, 801)
for i, t in enumerate(t_eval):
    ax1.plot(x, sol.y[:, i], label=f"$t={t:g}$")
    ax1.plot(xh, eksak(xh, t), "k:", lw=0.8)
ax1.text(0.2, 0.05, "tembaga", ha="center")
ax1.text(0.85, 0.55, "baja", ha="center")
ax1.set(xlabel="$x$", ylabel="$u$", xlim=(0, L))
ax1.legend(fontsize=7, loc="upper right")
for rerata, g in galat.items():
    ax2.loglog(daftar_N, np.array(g)[:, 1], "o-", ms=3, label=rerata)
Nr = np.array(daftar_N)
ax2.loglog(Nr, galat["harmonik"][0][1] * (Nr[0] / Nr)**2, "k:",
           lw=0.8, label="orde 2")
ax2.set_xticks(daftar_N, [f"{n}" for n in daftar_N])
ax2.minorticks_off()
ax2.set(xlabel="$N$", ylabel="galat maks pada $t=0.1$")
ax2.legend(fontsize=7)
fig.savefig("../gambar/bab07_komposit.pdf")
